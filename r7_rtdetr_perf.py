"""Short real-data RT-DETR training windows with fixed post-warmup accumulation."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
import subprocess
from time import perf_counter

from multimodal_config import TRAIN_PROJECT
from r7_rtdetr import FIT, SPLIT, WEIGHTS_URL, initialize, stop_requested, write_record
from train_bt import check_loss, disable_oom_retry, prepare_data


class WindowComplete(Exception):
    pass


def nvidia_snapshot():
    fields = 'memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.gr,pstate'
    result = subprocess.run(['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=5)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return {'fields': fields.split(','), 'rows': result.stdout.strip().splitlines()}


def summarize(samples, batch, accumulate, allocated, reserved, config, amp=False):
    seconds = sum(row['seconds'] for row in samples)
    images = sum(row['images'] for row in samples)
    updates = sum(row['optimizer_updates'] for row in samples)
    if not samples or seconds <= 0 or updates < 2:
        raise ValueError('Steady-state window must contain real optimizer updates')
    throughput = images / seconds
    return {
        'protocol': 'r7-rtdetr-training-perf-v1', 'config': config,
        'batch': batch, 'accumulate': accumulate, 'effective_batch': batch * accumulate,
        'amp': amp, 'images': images, 'sample_iterations': len(samples), 'optimizer_updates': updates,
        'images_per_second': throughput, 'iteration_seconds_mean': mean(row['seconds'] for row in samples),
        'iteration_seconds_median': median(row['seconds'] for row in samples),
        'loader_wait_seconds_mean': mean(row['loader_wait_seconds'] for row in samples),
        'train_compute_seconds_mean': mean(row['compute_seconds'] for row in samples),
        'peak_allocated_mib': allocated / 2**20, 'peak_reserved_mib': reserved / 2**20,
        'estimated_100ep_train_hours': 1400 * 100 / throughput / 3600,
        'estimate_limit': 'Training-only steady-state extrapolation. Excludes validation, saves and cold start.',
        'sampling_recipe': f"{'AMP' if amp else 'FP32'}, original augmentation, fixed nbs=16 accumulation and lr0 after 32 cold iterations; performance diagnostic only",
        'samples': samples,
    }


def run(args):
    import psutil
    import torch
    from ultralytics.models.rtdetr.train import RTDETRTrainer

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    run_dir = (TRAIN_PROJECT / args.name).resolve()
    run_dir.mkdir(parents=True)
    data = prepare_data(run_dir, args.dataset.resolve(strict=True), SPLIT, 'rgb')
    recipe = {**FIT, 'batch': args.batch, 'imgsz': args.imgsz, 'workers': args.workers,
              'warmup_epochs': 0.0, 'save': False, 'val': False, 'patience': 0, 'amp': args.amp}
    config = {'fit': recipe, 'weights': str(args.weights), 'weights_url': WEIGHTS_URL,
              'cold_iterations': args.warmup_iterations, 'sample_iterations': args.sample_iterations}
    write_record(run_dir / 'perf_config.json', config)
    model = initialize(args.weights)
    process = psutil.Process()
    process.cpu_percent()
    psutil.cpu_percent()
    state = {'previous_end': None, 'start': None, 'iteration': 0, 'updates': 0, 'samples': []}
    accumulate = 16 // args.batch
    snapshots = {'before': nvidia_snapshot()}

    class MeasuredTrainer(RTDETRTrainer):
        def preprocess_batch(self, batch):
            torch.cuda.synchronize(self.device)
            now = perf_counter()
            state['start'] = now
            state['loader_wait'] = 0.0 if state['previous_end'] is None else now - state['previous_end']
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            super().optimizer_step()
            state['updates'] += 1

    def start_batch(trainer):
        stop_requested(args.stop_file)
        state['updates_before'] = state['updates']
        if trainer.accumulate != accumulate or trainer.scaler.is_enabled() != args.amp:
            raise RuntimeError('Unexpected accumulation or AMP state during performance sampling')

    def end_batch(trainer):
        check_loss(trainer)
        torch.cuda.synchronize(trainer.device)
        end = perf_counter()
        state['iteration'] += 1
        if state['iteration'] > args.warmup_iterations:
            state['samples'].append({
                'seconds': end - state['previous_end'], 'images': args.batch,
                'loader_wait_seconds': state['loader_wait'], 'compute_seconds': end - state['start'],
                'optimizer_updates': state['updates'] - state['updates_before'],
                'cpu_system_percent': psutil.cpu_percent(), 'process_cpu_percent': process.cpu_percent(),
                'process_rss_mib': process.memory_info().rss / 2**20,
            })
        state['previous_end'] = end
        if state['iteration'] == args.warmup_iterations:
            torch.cuda.reset_peak_memory_stats(trainer.device)
        if len(state['samples']) >= args.sample_iterations:
            result = summarize(state['samples'], args.batch, accumulate, torch.cuda.max_memory_allocated(trainer.device),
                               torch.cuda.max_memory_reserved(trainer.device), config, args.amp)
            snapshots['after'] = nvidia_snapshot()
            result['nvidia'] = snapshots
            result['total_optimizer_updates'] = state['updates']
            result['processes'] = [
                {'pid': child.pid, 'name': child.name(), 'rss_mib': child.memory_info().rss / 2**20,
                 'cpu_user_seconds': child.cpu_times().user, 'cpu_system_seconds': child.cpu_times().system}
                for child in [process, *process.children(recursive=True)] if child.is_running()
            ]
            write_record(args.output, result)
            print(json.dumps({key: value for key, value in result.items() if key not in ('samples', 'config', 'nvidia')}), flush=True)
            raise WindowComplete()

    from ultralytics.engine import trainer as engine_trainer
    original_check_amp = engine_trainer.check_amp
    # The generic AMP probe downloads a model. This run measures AMP directly through the loss/backward path.
    engine_trainer.check_amp = lambda model: True
    model.add_callback('on_train_epoch_start', disable_oom_retry)
    model.add_callback('on_train_batch_start', start_batch)
    model.add_callback('on_train_batch_end', end_batch)
    try:
        model.train(trainer=MeasuredTrainer, data=str(data), device='0', project=str(TRAIN_PROJECT),
                    name=args.name, exist_ok=True, **recipe)
    except WindowComplete:
        return
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(76)
    finally:
        engine_trainer.check_amp = original_check_amp
    raise RuntimeError('Training ended without a complete performance sample')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run',))
    parser.add_argument('--name', required=True)
    parser.add_argument('--batch', type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument('--imgsz', type=int, choices=(640, 800, 960, 1024), required=True)
    parser.add_argument('--workers', type=int, choices=(0, 1, 2, 4), default=2)
    parser.add_argument('--amp', action='store_true', help='Measure CUDA AMP instead of the registered FP32 recipe')
    parser.add_argument('--weights', type=Path, default=Path('weights/pretrained/rtdetr-l.pt'))
    parser.add_argument('--dataset', type=Path, default=Path('datasets/Train2000'))
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--warmup-iterations', type=int, default=32)
    parser.add_argument('--sample-iterations', type=int, default=64)
    args = parser.parse_args()
    if args.name != Path(args.name).name or args.warmup_iterations < 16 or args.sample_iterations < 32:
        parser.error('Use a single run name and at least 16 cold / 32 measured iterations')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == '__main__':
    main()
