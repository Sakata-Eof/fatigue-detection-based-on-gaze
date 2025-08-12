# 基于注视点估计的疲劳度评估

## 🔆项目说明

该项目是本人本科毕业设计，收集了8个人疲劳与非疲劳状态下
的面部图像视频作为数据集，使用 [AFF-Net](https://github.com/vigil1917/AFF-Net)
得到注视点坐标并使用四种预处理方式处理坐标，
最后使用不同模型进行二分类，形成 benchmark 。

参考文献：[ Adaptive Feature Fusion Network for Gaze Tracking in Mobile Tablets](https://ieeexplore.ieee.org/abstract/document/9412205)

## ⚡QUICK START

### 数据预处理

运行 `sliceVideo.py`, 等待切分完成后再执行 `process.py` 进行注视点估计。
如需更改输入的视频，需要删除 `output` `pictures` 文件夹重新运行。

- 注意，输入的视频需面部清晰，有明显的眼部动作，如果视频采集使用的是手机相机竖屏录制，可能导致cv2读取出问题，自行重新编码解决

`3Dplot.py` 可用于生成处理后的注视点坐标3维图表。

### 模型训练与评估

运行 `train.py`, 训练结束后会自动生成benchmark图表。
训练的具体过程以及最佳超参数可以在 `model_training.log`
中查找。
`plot.py` 会基于上一次的训练结果生成benchmark。

### 重要变更（改进评估与工程健壮性）
- 按视频分组的划分与交叉验证，避免相邻帧带来的泄漏。
- 仅在训练集拟合归一化并应用于验证/测试集。
- 移除了将绝对帧编号作为特征的做法，保留差分/速度/加速度等时序统计。
- 统一跨平台路径保存（`benchmark/*.svg`）。
- 增加随机种子固定，结果更可复现。
- `process.py` 更健壮：支持 CPU 推理、缺图/异常帧跳过。

## 安装与环境配置

推荐使用 Conda（优先解决 `dlib/face_recognition` 的依赖），也提供 Pip + Ubuntu 的备选方案。

### 方式一：Conda（推荐）
1) 安装 Mamba/Conda（任选其一）。
2) 在项目根目录执行：
```bash
mamba env create -f environment.yml
mamba activate gaze-fatigue
```
- 如需 GPU（CUDA），将 `environment.yml` 里的 `cpuonly` 删除，并按你 CUDA 版本添加 `cudatoolkit`，或参考 PyTorch 官方安装指引。

### 方式二：Pip（Ubuntu/Debian 服务器）
1) 系统依赖（构建 dlib/face_recognition 所需）：
```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config \
  libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev \
  libboost-all-dev libssl-dev python3-dev
```
2) Python 依赖：
```bash
python3 -m pip install -U pip
# CPU 版 PyTorch（如需 GPU 请参考 PyTorch 官网）
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# 其余依赖
python3 -m pip install -r requirements.txt
```
- 如果 `dlib` 从源码编译耗时或失败，建议改用 Conda；或尝试从 `conda-forge` 安装：
```bash
mamba install -c conda-forge dlib face_recognition
```

### 常见问题
- dlib 编译失败：优先使用 Conda；确认已安装 `cmake`、`libopenblas-dev`、`liblapack-dev`、`python3-dev`。
- OpenCV GUI 相关错误：本项目使用 `opencv-python-headless`，无需 GUI；若使用桌面环境可改为 `opencv-python`。
- 字体渲染异常：项目内置 `MapleMonoNormalNL-NF-CN-Regular.ttf`，若仍有中文乱码，可在绘图代码中替换为系统可用字体。
- CUDA 选择：请按 [PyTorch 官方指南](https://pytorch.org/get-started/locally/) 选择与你驱动匹配的 CUDA 版本。


