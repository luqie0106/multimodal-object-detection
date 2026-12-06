# R47 Depth 与跨模态几何预研

## 当前结论

现有证据支持：Train2000 的 Depth 至少混有两种明显不同的图像编码；主流 16 位 PNG 在旧加载器中右移 8 位会丢失大部分可表示层级；零像素占比高。旧加载管线按同名文件拼接 RGB、IR 和 Depth，并要求数组空间尺寸能拼接，但这只能证明文件尺寸兼容和变换流程一致，不能证明三种传感器在场景中已精确配准。

R46 在固定八张 H600 图上测得 stride 8/16/32 的位移分量近限幅比例约 35.69% / 46.03% / 28.03%，采样位置有效率约 85.18% / 84.09% / 85.79%。这些统计来自冻结 RGBIR 模型的学习响应。它们不等于相机间真实像素位移；目前也没有把 RGB、IR、Depth 的几何位移和这些偏移逐图配对的直接证据。因此“真实错位导致偏移饱和”仍是未验证假设。

本轮继续使用天选 Linux CPU 对 Train2000 做 64 张确定性均匀文件名样本统计，并对 R46 固定八图计算小尺度边缘平移代理、连接已有 Final100 偏移饱和诊断。输出会记录每个输入文件及完整输入清单的 SHA-256。该运行不读标签、模型、检查点或 Test1000；不训练、不初始化 CUDA。最终代理位移与饱和度相关只作描述，八图样本不足以作因果结论。

## 已有证据（本轮复用）

- 旧清点记录 Train2000 中有 1,851 组 1920×1080 RGB/IR 与单通道 uint16 Depth PNG，另有 149 组 640×360 三模态 JPEG；PNG 与 JPEG Depth 编码不同。[R4 Codex 审查](MMD_R4_independent_research_codex.md#L125)
- 从训练侧抽查的 72 张 uint16 Depth PNG，原始唯一灰度中位数为 16,173，`>> 8` 后为 68；非零像素 P2/P50/P98 的逐图中位数约 3,220 / 7,603 / 18,648；零像素比例中位数 28.44%。16 张低分辨率 JPEG 抽查的零像素比例中位数为 73.59%。这说明编码层级和空洞值得单独处理，但不证明深度物理单位、零值语义或重新映射能改善检测。[R4 Codex 审查](MMD_R4_independent_research_codex.md#L127)
- 项目加载器以可见图路径改写同名模态目录，输出通道次序为 visible BGR、infrared BGR、depth；uint16 Depth 右移 8 位，彩色 Depth 转灰度。代码没有传感器几何校准步骤。[多模态加载器](../ultralytics/data/multimodal.py#L9)
- R36 曾提出把 300–20,000 作为 log-depth 映射范围，并将 uint8 JPEG 两平面置零；该文件是待验证编码合同，不是物理单位已确认或本轮模型效果证据。[R36 编码草案](../research/r36/depth16.py#L1)
- R46 Final100 的偏移、有效采样率和限制详见[R46 最终报告](MMD_R46_RGBIR_autopsy.md#L28)及本轮脚本读取的固定 CPU 诊断文件。stride 16 的高近限幅占比和仍较高的平均采样有效率并存；仅凭这两项无法判断物理配准或解释 AP。

## 本轮执行入口与边界

在天选 Linux 仓库根目录运行，外层 systemd 负责 CPU 亲和性、nice/ionice、线程上限、R45 更新速度监测、内存守护、日志和退出码。输出目录应预先留空且不在数据目录内：

```bash
CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
taskset -c 6,7 nice -n 19 ionice -c3 \
  .r45-envs/ltdetr/bin/python -B research/r47/depth_geometry.py \
  --dataset datasets/Train2000 \
  --output runs/ops/r47-prep-03/depth/results \
  --r46-cpu02 runs/ops/r46/cpu-02/results \
  --r46-cpu03 runs/ops/r46/cpu-03/results
```

脚本拒绝非 Linux、非空 CUDA_VISIBLE_DEVICES、根目录名不是 `Train2000`、样本数超出 8–128、输出位于数据树内及已有输出目录。抽样是按排序后文件名等间隔选择，不使用标签或结果。R46 的八张图来自既有清单 SHA `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`，并逐一复用 `Final100-diagnostics.json`。像素解码复用 OpenCV：RGB/IR 使用 loader 相同的 `IMREAD_COLOR` BGR 解码，Depth 使用 `IMREAD_UNCHANGED`，彩色 Depth 灰度化复用 `cv2.cvtColor`。另记录 Pillow 版本、Pillow 图像模式和 PNG IHDR 位深，避免依据 Pillow 对 16 位 PNG 的版本相关模式猜测原始类型。

边缘相关在 160 像素宽的小图上搜索有限平移，输出零平移相关、峰值、次峰比和换算位移。它是配准线索，不是传感器外参估计；深度洞、场景视差、运动物体、伪彩 IR、分辨率差和不同模态边缘都会影响结果。偏移饱和相关按 R46 图片名连接各尺度的近限幅比例，最多八个观测，不能据此作统计显著或因果判断。

运行产物：`runs/research/r47/prep-03/depth/results/depth_geometry.json`。本文件的运行数据段待 systemd stage 完成并拉回 canonical JSON 后补入；在读取 JSON 之前，不将既有八图统计写成本轮实测。

**坐标注意事项：**脚本的 `shift_full_pixels` 是原始输入图像坐标；R46 的 ±80 px 限幅和偏移统计使用两路直接缩放到 1280×1280 后的模型坐标。若原图大小为 `W×H`，方向分量须分别换算为 `dx_model = dx_full × 1280/W`、`dy_model = dy_full × 1280/H`，再计算模型坐标位移幅度并与模型限幅/饱和率作描述性关联。宽高分别换算，不能对非正方形原图使用一个统一缩放比例。原图边缘峰值仍只是图像配准代理，不是物理错位量。

## 决策边界

当前足以排除“仅文件同尺寸即可证明几何正确”以及“偏移饱和已证明真实错位”的说法。若本轮小图边缘代理在多个固定 R46 图上呈现稳定的非零峰值，可据此安排少量人工控制点或标定审查；若峰值弱或互相冲突，应将结果记为代理无辨识力，不做大规模参数搜索。无论相关性如何，Depth 的单位、传感器来源、零值含义与精确外参仍需数据发布方或设备资料才能确认。
