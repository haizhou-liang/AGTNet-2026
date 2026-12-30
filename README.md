1. Environment Installation
Use Python 3.12 (64-bit). On Windows:

powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
On Linux, change the activation command to source .venv/bin/activate. If PowerShell prohibits activation, you can directly use .venv\Scripts\python.exe in place of all subsequent python commands.

Whether CUDA is available depends on the GPU and driver; by default, the GPU is selected automatically, otherwise the CPU is used. Use --device cuda:0 to require the GPU, and --device cpu to specify the CPU.

2. First Check Whether It Can Run
text
python run_agtnet.py --dataset activity --grid-size 96 --radius-multiplier 2 --device cpu --smoke
This command uses the first 64 windows of each split and at most 2 epochs to check the training, validation, saving, and testing workflow. It is not a formal result.

3. Four-Dataset Training and Seed Selection
Enter the project directory and run the following commands separately. For each dataset, five different seeds are randomly sampled, and training starts from random initialization. The device is automatically selected by default, using the GPU if available and otherwise the CPU; the actual seeds used will be written to the run configuration and result files.

text
python -B run_agtnet.py --dataset activity --grid-size 96 --radius-multiplier 2 --tau 0.016 --runs 5
python -B run_agtnet.py --dataset physionet --grid-size 24 --radius-multiplier 4 --tau 0.020833328366279602 --runs 5
python -B run_agtnet.py --dataset ushcn --grid-size 96 --radius-multiplier 2 --tau 0.009499981999397278 --runs 5
python -B run_agtnet.py --dataset mimic --grid-size 12 --radius-multiplier 3 --tau 0.033692240715026855 --runs 5
When specifying five seeds yourself, append --seeds and the five seeds to the end of the corresponding command, for example --seeds 1 2 3 4 5; for a single training run, use --runs 1 --seed 42, where 42 can likewise be replaced. If neither --seed nor --seeds is specified, seeds are randomly sampled.

The defaults are Adam, learning rate 0.001, weight decay 0, batch size 32, at most 1000 epochs, and early stopping after 50 epochs. Both training and evaluation use the per-variable masked error protocol; best.ckpt is saved according to the lowest validation MSE and then tested.

The package does not provide a preset list of experimental seeds. Numerical differences may occur across GPUs, systems, and CUDA/PyTorch versions, and final metrics are not guaranteed to be bit-for-bit identical.

4. Customization and Evaluation
text
python run_agtnet.py --dataset activity --grid-size 48 --radius-multiplier 3 --seed 42 --epochs 1000 --patience 50 --batch-size 32 --lr 0.001
python run_agtnet.py --dataset physionet --grid-size 24 --radius-multiplier 4 --tau-policy train-median --runs 5
python run_agtnet.py --dataset activity --checkpoint results/actual_run_directory/seed_actual_seed/best.ckpt
python run_agtnet.py --help
--grid-size specifies the number of grid points in the shared temporal grid and also determines the number of learnable time scales. --radius-multiplier specifies the radius multiplier. The neighborhood radius of each grid point equals the time scale of that point multiplied by this multiplier. Activity's default initial time scale is 0.016 (corresponding to 64 ms). The other three datasets use by default the median of positive time intervals between adjacent valid observations of the same variable in historical windows of the training set. All four training commands in Section 3 explicitly specify the initial time scale via --tau. The number of --seeds must equal --runs; when only --seed is set, consecutive seeds are used; when neither is set, seeds are randomly sampled.

Results are written by default to a newly created results/dataset_timestamp/, containing the configuration, best.ckpt for each seed, progress.json, result.json, and the summary summary.json. --output-dir can change the output parent directory. --checkpoint evaluates weights.

5. Files and Data
AGTNet/model.py: adaptive local encoding on a shared temporal grid, intra-variable attention, cross-variable attention, and future query decoding.

AGTNet/kernels.py: TKA Gaussian kernel aggregation.

AGTNet/_initialization.py: preserves the original model's random initialization consumption order and is a reproducibility dependency.

AGTNet/experiment.py, cli.py, run_agtnet.py: training, evaluation, and command line.

lib/data.py, evaluation.py: data and masked metrics; the remaining lib files are existing processing interfaces.

data/prepared_*.pt: the three complete frozen caches for the current experiments, including train/val/test; no need to download or re-split the data.

data/manifest.json: cache sizes and SHA256, used to verify file integrity.

The MIMIC dataset is restricted-release. If you need the corresponding dataset for experiments and reproduction, you can apply to the official source for dataset use.

By default, data is located relative to the project root, independent of the extraction path and launch directory. --prepared-data supports replacing the cache; it must contain splits and metadata. --data-root is a compatibility interface for processed caches; to reproduce this package, use the frozen caches shipped with the package to keep splits, normalization, and windows consistent. The cache may retain source paths as metadata, but they are not runtime dependencies.

The model selects real observations according to the observation mask, preserves true zeros, and does not use interpolation or pre-convolution. All variables within each window share the same temporal grid. Each grid point on the shared temporal grid independently learns a time scale; the time scale at the same index is shared across different windows and different variables. Hard neighborhood boundaries do not participate in differentiation; time scales are updated through relative temporal encoding and Gaussian weights within the neighborhood. The model adds the grid temporal encoding only once after local aggregation. The model outputs [1,B,Q,N].

## 1. 安装环境

使用 Python 3.12（64 位）。Windows：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux 激活命令改为 `source .venv/bin/activate`。如果 PowerShell 禁止激活，可直接用 `.venv\Scripts\python.exe` 替代后续所有 `python`。

CUDA 是否可用取决于显卡和驱动；默认自动选择 GPU，否则 CPU。使用 `--device cuda:0` 可要求 GPU，`--device cpu` 可指定 CPU。

## 2. 先检查能否运行

```text
python run_agtnet.py --dataset activity --grid-size 96 --radius-multiplier 2 --device cpu --smoke
```

此命令使用每个划分前 64 个窗口、最多 2 轮，检查训练、验证、保存和测试流程，不是正式结果。

## 3. 四数据集训练与种子选择

进入项目目录，分别运行以下命令。每个数据集随机抽取五个不同种子，从随机初始化开始训练。设备默认自动选择 GPU，否则使用 CPU；实际使用的种子会写入运行配置和结果文件。

```text
python -B run_agtnet.py --dataset activity --grid-size 96 --radius-multiplier 2 --tau 0.016 --runs 5
python -B run_agtnet.py --dataset physionet --grid-size 24 --radius-multiplier 4 --tau 0.020833328366279602 --runs 5
python -B run_agtnet.py --dataset ushcn --grid-size 96 --radius-multiplier 2 --tau 0.009499981999397278 --runs 5
python -B run_agtnet.py --dataset mimic --grid-size 12 --radius-multiplier 3 --tau 0.033692240715026855 --runs 5
```

自行指定五个种子时，在对应命令末尾添加 `--seeds` 和五个种子，例如 `--seeds 1 2 3 4 5`；单次训练使用 `--runs 1 --seed 42`，其中 42 同样可以替换。不指定 `--seed` 或 `--seeds` 时随机抽取。

默认 Adam、学习率0.001、weight decay 0、batch size 32、最多1000轮、早停50轮。训练和评估均采用逐变量掩码误差口径，按最低验证MSE保存best.ckpt并测试。

包内不提供预设的实验种子清单。跨GPU、系统、CUDA/PyTorch版本可能有数值差异，不能保证最终指标逐位相同。

## 4. 自定义与评估

```text
python run_agtnet.py --dataset activity --grid-size 48 --radius-multiplier 3 --seed 42 --epochs 1000 --patience 50 --batch-size 32 --lr 0.001
python run_agtnet.py --dataset physionet --grid-size 24 --radius-multiplier 4 --tau-policy train-median --runs 5
python run_agtnet.py --dataset activity --checkpoint results/实际运行目录/seed实际种子/best.ckpt
python run_agtnet.py --help
```

`--grid-size` 指定共享时间网格的网格点数，也决定可学习时间尺度的数量。`--radius-multiplier` 指定半径倍数。每个网格点的邻域半径等于该点的时间尺度乘以这一倍数。Activity 的默认初始时间尺度为 0.016（对应 64 ms）。其余三个数据集默认使用训练集历史窗口中同一变量相邻有效观测之间正时间间隔的中位数。第 3 节的四条训练命令均通过 `--tau` 显式指定初始时间尺度。`--seeds` 数量必须等于 `--runs`；只设 `--seed` 时使用连续种子；都不设则随机抽取。

结果默认写入新建的 `results/数据集_时间戳/`，包含配置、各种子 `best.ckpt`、`progress.json`、`result.json` 和汇总 `summary.json`。`--output-dir` 可改输出父目录。`--checkpoint` 评估权重。

## 5. 文件与数据

- `AGTNet/model.py`：共享时间网格上的自适应局部编码、变量内部注意力、跨变量注意力及未来查询解码。
- `AGTNet/kernels.py`：TKA 高斯核聚合。
- `AGTNet/_initialization.py`：保留原模型随机初始化消耗顺序，是复现依赖。
- `AGTNet/experiment.py`、`cli.py`、`run_agtnet.py`：训练、评估及命令行。
- `lib/data.py`、`evaluation.py`：数据与掩码指标；其余 lib 文件为已有处理接口。
- `data/prepared_*.pt`：当前实验的三个完整冻结缓存，包含 train/val/test，无需下载或重新划分数据。
- `data/manifest.json`：缓存大小和 SHA256，用于核对文件完整性。

MIMIC数据集属限制发布，若需要对应数据集进行实验和复现可自行向官方进行数据集使用申请。

默认数据相对于项目根目录定位，与解压路径和启动目录无关。`--prepared-data` 支持替换缓存；其中必须包含 splits 和 metadata。`--data-root` 是已处理 processed 缓存的兼容接口；复现本包请使用随包冻结缓存，以保持划分、归一化和窗口一致。缓存内可能保留来源路径作为元数据，不作为运行依赖。

模型按观测掩码选择真实观测，保留真实零值，不使用插值或预卷积。每个窗口内的所有变量共用同一张时间网格。共享时间网格上的每个网格点独立学习一个时间尺度，同一索引的时间尺度在不同窗口和不同变量之间共享。硬邻域边界不参与求导，时间尺度通过邻域内的相对时间编码和高斯权重更新。模型仅在局部聚合后加入一次网格时间编码。模型输出 `[1,B,Q,N]`。
