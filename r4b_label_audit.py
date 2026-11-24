"""Build human review packets from archived training labels and existing CPU-readable candidates."""

import argparse
from collections import Counter
import csv
from html import escape
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from random import Random
from statistics import median
from warnings import catch_warnings, filterwarnings
from zipfile import Path as ZipPath, ZipFile

from PIL import Image, ImageDraw

from e05_competition_eval import Box, CLASSES, iou, read_labels, top_predictions, write_json
from postproc_eval import above_cutoff
from r3_evaluate import VAL, fused_boxes, load_members, read_gzip, unpack
from r3_long_eval import B2_CACHE, B2_REFERENCE, digest
from r4a_quality_geometry import validate_bundle
from r4a_scene_split import load_split
from r4b_evaluate import load_history


DIAGNOSTICS = Path("runs/val/mmd-r4-claude-diagnostics")
FOLD_CACHE = Path("runs/val/mmd-r4a-fold0-candidates.json.gz")
SCENE_SPLIT = Path("runs/val/mmd-r4a-scene-reviewed.json")
SCENE_DRAFT = Path("runs/val/mmd-r4a-scene-draft/scene_split.draft.json")
RARE = ("ball", "tricycle", "boat", "uav")
PRIORITY = ("light", "car", "sign", "person", *RARE)
VERDICTS = ("明确漏标", "疑似漏标", "GT 框定位异常", "类别标注错误", "模型真实误检",
            "模型共同定位偏差", "无法确定", "重复标注", "标签相符")
MODALITIES = ("visible", "infrared", "depth")
CONSENSUS = ("r0_1024", "r1_1280", "b2long_1024", "b2_1024", "b1024")
COLORS = ("#ffbd3d", "#28d8ff", "#ff77e2", "#ff863b", "#b1a0ff", "#d9ff3c", "#6bccff",
          "#f77971", "#ededed", "#c8a079", "#ad99be", "#ffcaca")


def best_iou(box, targets, *, same=True):
    return max((iou(box.xyxy, gt.xyxy) for gt in targets if (gt.category == box.category) == same), default=0.0)


def background_cases(truth, predictions):
    """Use Claude diag9's exact classification with the original unrounded WBF stream."""
    for stem, boxes in predictions.items():
        for box in top_predictions(boxes):
            if box.confidence < .5:
                break
            # Same-class IoU < .1 cannot have matched any GT at .50, even before greedy tie-breaking.
            if best_iou(box, truth[stem]) < .1 and best_iou(box, truth[stem], same=False) < .5:
                yield stem, box


def residual_cases(truth, members):
    """Recreate the per-GT contributor selection of Claude diag3, then rank review leads."""
    complete = []
    for stem, targets in truth.items():
        for gt in targets:
            matches = {}
            for name, rows in members.items():
                candidates = [box for box in rows[stem] if box.category == gt.category
                              and box.confidence >= .3 and iou(box.xyxy, gt.xyxy) >= .5]
                if not candidates:
                    break
                matches[name] = max(candidates, key=lambda box: box.confidence)
            if len(matches) != len(members):
                continue
            picks = list(matches.values())
            center = Box(gt.category, tuple(sum(column) / len(picks) for column in zip(*(b.xywh for b in picks))))
            agreement = median(iou(a.xyxy, b.xyxy) for a, b in combinations(picks, 2))
            with_gt = iou(gt.xyxy, center.xyxy)
            complete.append((stem, gt, matches, agreement, with_gt, center))
    return complete


def local_predictions(stem, anchor, members):
    """Give reviewers the most overlapping box per named stream around the case, including wrong classes."""
    rows = {}
    for name, per_image in members.items():
        if stem not in per_image:
            continue
        box = max(per_image[stem], key=lambda b: (iou(anchor.xyxy, b.xyxy), b.confidence), default=None)
        if box is not None and iou(anchor.xyxy, box.xyxy) >= .1:
            rows[name] = box
    return rows


def frame(stem, truth, *, anchor, predictions=None):
    return dict(stem=stem, truth=truth[stem], predictions=predictions or {}, anchor=anchor)


def case(kind, category, *frames, **evidence):
    return dict(kind=kind, category=category, frames=list(frames), evidence=evidence)


def box_record(box, targets):
    return {"class_id": box.category, "class": CLASSES[box.category], "confidence": box.confidence,
            "xyxy_normalized": box.xyxy, "max_same_class_gt_iou": best_iou(box, targets),
            "max_other_class_gt_iou": best_iou(box, targets, same=False)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def select_rare(truth, scope, predictions, members):
    cases = []
    rng = Random(20261124)
    for name in RARE:
        category = CLASSES.index(name)
        sample = [stem for stem in sorted(scope) if any(b.category == category for b in truth[stem])]
        rng.shuffle(sample)
        for stem in sample[:5]:
            gt = next(box for box in truth[stem] if box.category == category)
            rows = local_predictions(stem, gt, members)
            if stem in predictions:
                rows.update(local_predictions(stem, gt, {"WBF": predictions}))
            cases.append(case("rare_class_sample", name, frame(stem, truth, predictions=rows, anchor=gt),
                              sample_seed=20261124, eligible_images=len(sample)))
    return cases


def duplicate_gt_cases(truth, stems, members):
    for stem in sorted(stems):
        for box, count in Counter(truth[stem]).items():
            if count > 1:
                yield case("duplicate_gt", CLASSES[box.category],
                           frame(stem, truth, predictions=local_predictions(stem, box, members), anchor=box),
                           repeated_gt_rows=count)


def exact_cross_pairs(archive, index, historical, train):
    by_metadata = {}
    for stem in train:
        item = index[stem]["visible"]
        by_metadata[item.file_size, item.CRC] = stem
    pairs = []
    for stem in historical:
        item = index[stem]["visible"]
        other = by_metadata.get((item.file_size, item.CRC))
        if other and archive.read(item) == archive.read(index[other]["visible"]):
            pairs.append((stem, other))
    return pairs


def pair_case(left, right, mode, truth, historical_members, training_oof, **details):
    directional = [[best_iou(box, truth[other]) for box in truth[stem]] for stem, other in ((left, right), (right, left))]
    views = []
    for stem, overlaps, members in zip((left, right), directional, (historical_members, training_oof)):
        anchor = truth[stem][min(range(len(overlaps)), key=overlaps.__getitem__)]
        views.append(frame(stem, truth, predictions=local_predictions(stem, anchor, members), anchor=anchor))
    return case(mode, "multiple", *views, same_class_label_iou_by_frame=directional, **details)


def write_packet(output, archive, index, cases, *, guidance):
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    previews = {}
    rows, checks, sections = [], [], []
    for number, entry in enumerate(cases, start=1):
        case_id = f"{number:03d}"
        sections.append(f'<details id="case-{case_id}"><summary>{case_id} · {entry["kind"]} · '
                        f'{escape(entry["category"])} · {", ".join(escape(v["stem"]) for v in entry["frames"])}</summary>')
        sections.append(f'<pre>{escape(json.dumps(entry["evidence"], ensure_ascii=False, indent=2))}</pre>')
        case_frames = []
        for view in entry["frames"]:
            stem, gt, preds, anchor = (view[key] for key in ("stem", "truth", "predictions", "anchor"))
            originals = {modality: item.filename for modality, item in index[stem].items()}
            if stem not in previews:
                for modality, name in originals.items():
                    with Image.open(BytesIO(archive.read(name))) as img:
                        if modality == "depth" and img.mode in {"I", "I;16", "I;16B", "I;16L"}:
                            img = img.convert("I").point(lambda x: x * (255 / 20000)).convert("L")
                        img.convert("RGB").save(images / f"{stem}-{modality}.jpg", quality=90)
                previews[stem] = {modality: f"images/{stem}-{modality}.jpg" for modality in MODALITIES}
            with Image.open(output / previews[stem]["visible"]) as original:
                canvas = original.copy()
            width, height = canvas.size
            draw = ImageDraw.Draw(canvas)
            style = [(box, "#6bff80", f"GT{i + 1}") for i, box in enumerate(gt)]
            style += [(box, COLORS[i], f"P{i + 1}") for i, box in enumerate(preds.values())]
            for box, color, name in style:
                x1, y1, x2, y2 = (round(value * scale) for value, scale in zip(box.xyxy, (width, height, width, height)))
                draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
                draw.text((max(0, x1), max(0, y1 - 12)), name, fill=color, stroke_width=1, stroke_fill="#161616")
            overlay = f"images/{case_id}-{stem}-overlay.jpg"
            canvas.save(output / overlay, quality=91)
            pred_rows = []
            for source, box in preds.items():
                row = dict(source=source, **box_record(box, gt), case_anchor_iou=iou(box.xyxy, anchor.xyxy))
                if source == "mean box":
                    row["confidence"] = None
                pred_rows.append(row)
            case_frames.append(dict(stem=stem, archive_members=originals, images=previews[stem], overlay=overlay,
                                    anchor=box_record(anchor, gt), gt=[dict(class_id=b.category, xyxy_normalized=b.xyxy)
                                                                       for b in gt], predictions=pred_rows))
            sections.append(f'<h3>{escape(stem)}</h3><a href="{overlay}"><img loading="lazy" src="{overlay}"></a><p>')
            sections.extend(f'<a href="{href}">{modality}</a> ' for modality, href in previews[stem].items())
            sections.append(' · '.join(escape(path) for path in originals.values()) + '</p>')
            sections.append('<table><tr><th>框</th><th>来源</th><th>类别</th><th>分数</th><th>同类 GT IoU</th>'
                            '<th>其他类 GT IoU</th><th>焦点框 IoU</th></tr>')
            for i, box in enumerate(gt, 1):
                sections.append(f'<tr><td><span style="border-left:6px solid #6bff80">GT{i}</span></td>'
                                f'<td>原标注</td><td>{escape(CLASSES[box.category])}</td>'
                                f'<td>—</td><td>—</td><td>—</td><td>{iou(box.xyxy, anchor.xyxy):.3f}</td></tr>')
            for i, (row, color) in enumerate(zip(pred_rows, COLORS), 1):
                confidence = "—" if row["confidence"] is None else f'{row["confidence"]:.3f}'
                sections.append(f'<tr><td><span style="border-left:6px solid {color}">P{i}</span></td>'
                                f'<td>{escape(row["source"])}</td><td>{escape(row["class"])}</td>'
                                f'<td>{confidence}</td><td>{row["max_same_class_gt_iou"]:.3f}</td>'
                                f'<td>{row["max_other_class_gt_iou"]:.3f}</td><td>{row["case_anchor_iou"]:.3f}</td></tr>')
            sections.append("</table>")
        sections.append("</details>")
        rows.append(dict(case_id=case_id, **{k: v for k, v in entry.items() if k != "frames"}, frames=case_frames))
        checks.append([case_id, entry["kind"], entry["category"], " / ".join(f["stem"] for f in entry["frames"]),
                       f"index.html#case-{case_id}", "", "", ""])
    (output / "index.html").write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>MMD 标签人工复核</title>'
        '<style>body{font:16px system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem}img{max-width:100%}'
        'details{border-bottom:1px solid #aaa;padding:.55rem 0}summary{cursor:pointer}td,th{padding:.25rem;text-align:left}'
        'pre{white-space:pre-wrap}a{margin-right:.5rem}</style><h1>MMD 标签人工复核</h1>'
        f'<p>{escape(guidance)}</p><p>深度图仅供查看，16-bit 预览映射 0–20000。表格中的原始图像路径指向 Train2000.zip。'
        f'全分辨率 RGB、红外和深度预览可以单击打开。</p><p>结果填写 <a href="review.csv">review.csv</a>。'
        f'允许值 {"、".join(VERDICTS)}。</p>' + "\n".join(sections) + "</html>",
        encoding="utf-8")
    with (output / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case_id", "lead", "class", "images", "panel", "reviewer", "verdict", "notes"))
        writer.writerows(checks)
    write_json(output / "evidence.json", dict(review_status="pending_human", verdicts=VERDICTS, record=rows))
    return {"cases": dict(Counter(entry["kind"] for entry in cases)), "images": len(previews)}


def run(args):
    historical, members, report = load_history()
    split, train = load_split(args.scene_split)
    excluded_scenes = {split["scene_groups"][stem] for stem in historical}
    eligible_train = {stem for stem in train if split["scene_groups"][stem] not in excluded_scenes}
    fold = read_gzip(args.fold_candidates)
    validate_bundle(fold, split, digest(args.scene_split))
    evaluate = set(split["roles"]["evaluate"])
    training_oof = {f"Fold0 E {row['name']}": unpack({stem: row["predictions"][stem] for stem in sorted(evaluate)})
                    for row in fold["members"]}
    members["b1024"] = load_members(report["holdout_sha256"], historical.keys())["b1024"]
    residual_members = {name: members[name] for name in ("r0_1024", "r1_1280", "b2long_1024")}
    if args.b2_cache.is_file():
        b2_ref = read_json(B2_REFERENCE)
        b2 = unpack(read_gzip(args.b2_cache))
        input_hashes = {name.replace(chr(92), "/"): sha for name, sha in report["input_sha256"].items()}
        if digest(args.b2_cache) != input_hashes[B2_CACHE.as_posix()] or b2_ref["holdout_sha256"] != digest(VAL):
            raise ValueError("B2 60-epoch candidates differ from the frozen inputs")
        if b2.keys() != historical.keys():
            raise ValueError("B2 60-epoch candidate IDs differ from the old holdout")
        residual_members["b2_1024"] = b2
    residual_members["b1024"] = members["b1024"]
    winners = report["cases"]["replace_b2long_add_r0_r1"]["members"]
    with ZipFile(args.train_zip) as archive:
        root = ZipPath(archive)
        truth = {stem: read_labels(root / "labels" / f"{stem}.txt")[0] for stem in (*historical, *train)}
        index = {stem: {} for stem in truth}
        for item in archive.infolist():
            path = Path(item.filename)
            if path.parent.name in MODALITIES and path.stem in index:
                index[path.stem][path.parent.name] = item
        old_truth = {stem: truth[stem] for stem in historical}
        with catch_warnings():
            # The frozen WBF already discards clipped zero-area boxes, as logged by R4-A.
            filterwarnings("ignore", message="Zero area box skipped", module=r"ensemble_boxes\.ensemble_boxes_wbf")
            wbf = fused_boxes({name: members[name] for name in winners}, historical)
        wbf = {stem: above_cutoff(wbf[stem]) for stem in historical}
        backgrounds = list(background_cases(old_truth, wbf))
        by_class = Counter(CLASSES[box.category] for _, box in backgrounds)
        original_bg = read_json(DIAGNOSTICS / "diag9.result.json")
        if {k: by_class[k] for k in CLASSES} != original_bg["hi_conf_background_FP_by_class"]:
            raise ValueError(f"Background cases do not reproduce Claude diag9: {by_class}")
        category_order = tuple(dict.fromkeys((*PRIORITY, *CLASSES)))
        backgrounds.sort(key=lambda pair: (category_order.index(CLASSES[pair[1].category]),
                                           -pair[1].confidence, pair[0]))
        historical_cases = [case("high_conf_background", CLASSES[box.category],
                                 frame(stem, truth, predictions={"frozen WBF": box, **local_predictions(stem, box, members)},
                                       anchor=box), confidence_cutoff=.5,
                                 max_same_class_gt_iou=best_iou(box, truth[stem]),
                                 max_other_class_gt_iou=best_iou(box, truth[stem], same=False))
                            for stem, box in backgrounds]
        residuals = residual_cases(old_truth, residual_members)
        for category_name in category_order:
            chosen = sorted((row for row in residuals if CLASSES[row[1].category] == category_name
                             and row[3] >= .80 and row[4] <= .70), key=lambda row: (row[4], -row[3], row[0]))[:5]
            for stem, gt, matches, agreement, with_gt, center in chosen:
                historical_cases.append(case("shared_localization_residual", category_name,
                                             frame(stem, truth, predictions={**matches, "mean box": center}, anchor=gt),
                                             median_pairwise_model_iou=agreement, mean_box_gt_iou=with_gt,
                                             models=list(matches)))
        historical_cases.extend(select_rare(truth, historical, wbf, members))
        historical_cases.extend(duplicate_gt_cases(truth, historical, members))
        training_cases = select_rare(truth, evaluate, {}, training_oof)
        draft = read_json(args.scene_draft)
        cross_links = {(a, b) if a in historical else (b, a)
                       for a, b in draft["visual_links"] if (a in historical) != (b in historical)}
        cross_cases = []
        exact = exact_cross_pairs(archive, index, historical, train)
        for a, b in exact:
            cross_cases.append(pair_case(a, b, "exact_rgb_duplicate", truth, members, {},
                                         RGB_bytes_equal=True, Depth_bytes_equal=archive.read(index[a]["depth"]) ==
                                         archive.read(index[b]["depth"]),
                                         IR_bytes_equal=archive.read(index[a]["infrared"]) == archive.read(index[b]["infrared"])))
        # Reuse the original nearest pair list when available. The durable draft preserves the visual link candidates.
        original_links = read_json(args.codex_links) if args.codex_links else None
        if original_links is not None:
            near = [(a, b, {"pHash_distance": p, "dHash_fraction": d, "grayscale_mae": m, "stronger_gate": strong})
                    for p, d, m, a, b, strong in original_links]
            near.sort(key=lambda row: (not row[2]["stronger_gate"], row[2]["grayscale_mae"], row[0]))
        else:
            near = [(a, b, {}) for a, b in sorted(cross_links)[:88]]
        cross_cases += [pair_case(a, b, "near_image_pair", truth, members, {}, **details)
                        for a, b, details in near if (a, b) not in exact]
        # Check training-side duplicate evidence only in scenes detached from the old holdout.
        train_links = [(a, b) for a, b in draft["visual_links"] if {a, b} <= eligible_train]
        train_links = sorted(train_links, key=lambda pair: (-len(set(pair) & evaluate), pair))
        training_cases += [pair_case(a, b, "training_near_image_pair", truth, training_oof, training_oof)
                           for a, b in train_links[:12]]
        training_cases.extend(duplicate_gt_cases(truth, eligible_train, training_oof))
        args.output.mkdir()
        if original_links is not None:
            write_json(args.output / "cross_split_links.json", original_links)
        historical_summary = write_packet(args.output / "historical", archive, index, historical_cases,
                                          guidance="旧 600 张的误差诊断。用于人工解释，不进入训练、调参或选模。")
        cross_summary = write_packet(args.output / "cross_split_diagnostic", archive, index, cross_cases,
                                     guidance="旧留出与原训练侧的配对只用于诊断。运动、遮挡、模态时间差与标注规范均可能造成差异。")
        train_summary = write_packet(args.output / "training_side", archive, index, training_cases,
                                     guidance="训练侧审查独立于旧 600 张及其场景。仅 Fold0 E 有折外框；邻图或重复 GT 缺少折外框时显示原标注。")
    summary = dict(review_status="pending_human", background_candidates=len(backgrounds),
                   background_by_class={name: by_class[name] for name in CLASSES},
                   localization_residual_models=list(residual_members),
                   localization_residual_missing=[name for name in CONSENSUS if name not in residual_members],
                   localization_residual_eligible_gt=len(residuals),
                   localization_residual_original_aggregate=str(DIAGNOSTICS / "diag3.result.json"),
                   exact_cross_split_pairs=len(exact),
                   near_cross_split_source="cross_split_links.json" if original_links is not None else str(args.scene_draft),
                   training_side_isolated_images=len(eligible_train), training_oof_images=len(evaluate),
                   historical=historical_summary, cross_split_diagnostic=cross_summary, training_side=train_summary)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scene-split", default=SCENE_SPLIT, type=Path)
    parser.add_argument("--scene-draft", default=SCENE_DRAFT, type=Path)
    parser.add_argument("--fold-candidates", default=FOLD_CACHE, type=Path)
    parser.add_argument("--b2-cache", default=B2_CACHE, type=Path)
    parser.add_argument("--codex-links", type=Path, help="Original Codex nearest visual links JSON, if retained")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
