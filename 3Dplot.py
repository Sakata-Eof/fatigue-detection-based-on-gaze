import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

# 设置数据路径
data_path = "output"

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
# 创建3D图
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

# 存储所有数据的列表
all_data = []

# 遍历目录并加载数据
# 动态遍历存在的人员/视频文件夹
def iter_person_dirs(root):
    if not os.path.exists(root):
        return []
    for entry in sorted(os.listdir(root)):
        full = os.path.join(root, entry)
        if os.path.isdir(full):
            yield entry

for person_id in iter_person_dirs(data_path):
    for label in ["f", "nf"]:  # 'f' 和 'nf' 文件夹
        folder_path = os.path.join(data_path, person_id, label)
        gaze_file_path = os.path.join(folder_path, "gaze.txt")

        if os.path.exists(gaze_file_path):
            # 读取数据
            data = pd.read_csv(
                gaze_file_path,
                delim_whitespace=True,
                header=None,
                names=["frame", "gaze_x", "gaze_y"],
            )
            if label == "f":
                data["label"] = "fatigue"
            else:
                data["label"] = "not fatigue"

            # 将数据添加到总数据列表
            all_data.append(data)

# 合并所有数据
if len(all_data) == 0:
    raise SystemExit("No gaze data found under 'output/'. Run process.py first.")

all_data = pd.concat(all_data, ignore_index=True)
zhfont1 = matplotlib.font_manager.FontProperties(
    fname="MapleMonoNormalNL-NF-CN-Regular.ttf"
)
# 绘制三维散点图
for label in ["f", "nf"]:
    # 选择数据
    if label == "f":
        label_data = all_data[all_data["label"] == "fatigue"]
        label_cn = "疲劳"
    else:
        label_data = all_data[all_data["label"] == "not fatigue"]
        label_cn = "不疲劳"
    # 设置颜色：'f' 为红色，'nf' 为蓝色
    color = "r" if label == "f" else "b"

    # 绘制散点图
    ax.scatter(
        label_data["gaze_x"],
        label_data["gaze_y"],
        label_data["frame"],
        c=color,
        label=label_cn,
        alpha=0.6,
        s=10,
    )

# 设置轴标签
ax.set_xlabel("X", fontproperties=zhfont1)
ax.set_ylabel("Y", fontproperties=zhfont1)
ax.set_zlabel("帧", fontproperties=zhfont1)

# 设置投影方向
ax.view_init(azim=150, elev=30)  # elev 是仰角，azim 是方位角

# 设置标题
ax.set_title("注视点坐标的3D散点图", fontproperties=zhfont1)

# 添加图例
ax.legend()
plt.savefig("scatter.svg")
# 显示图形
plt.show()
