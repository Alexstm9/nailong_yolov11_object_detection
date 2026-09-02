# 基于YoloV11的奶龙检测项目

## 项目简介

本项目使用 YOLOv11 目标检测算法进行训练来实现对"奶龙"自动检测和识别。

# 一、前期准备

## 硬件准备
1. Windows系统
2. Nvidia显卡/AMD卡 不然就只能用CPU跑
3. 较大的内存≥16G

## 软件准备

1. 源代码 YOLO本体
2. Anaconda 管理环境
3. YOLO环境 python+一堆包
4. Pycharm 写代码

# 二、安装环境

1. 安装YOLO源代码
   
   下载[YOLOv11官方源代码](https://github.com/ultralytics)

   使用参考：[Ultralytics官网](https://www.ultralytics.com/)
   
   下载需要的训练模型：https://github.com/ultralytics/assets/releases 并放在源码文件夹下

   比如yolo11s.pt

2. 安装Anaconda
    
    下载[Anaconda](https://www.anaconda.com/download)

    熟悉Anaconda Prompt

    设置conda和pip镜像([清华镜像](https://mirrors.tuna.tsinghua.edu.cn/help/anaconda/))

    Anaconda Prompt 中输入：`notepad .condarc`

    粘贴：
	```
	channels:
	- defaults
	show_channel_urls: true
	default_channels:
	- https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
	- https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
	- https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2
	custom_channels:
	conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
	pytorch: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
	```
	输入：`type .condarc.txt` 检查是否成功

	`ren .condarc.txt .condarc` 重命名为.condarc

	设置[pip镜像](https://mirrors.wars.cat/help/pypi/)

	Prompt运行：`pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`

3. 安装YOLO环境
   
	`conda env list` 显示所有环境

	`conda create -n yolo python=3.11` 安装YOLO环境

	`conda activate yolo` 进入YOLO环境

4. 安装PyTorch
   
	安装什么版本的PyTorch取决于：CUDA版本+是否是50系显卡/CPU训练

	以下采用CUDA（非50系列）来演示安装

	Anaconda中输入：`nvida-smi`查看CUDA版本（需要>=11.8），版本低需重新安装显卡驱动

	浏览器[pytorch.org](https://pytorch.org/)安装，**注意需要安装CUDA对应版本，在anaconda prompt先激活YOLO环境再执行pip命令**

	pytorch下载慢可以<kbd>Ctrl</kbd>+<kbd>S</kbd>先暂停下载，使用镜像源下载

	pytorch即使你安装好了也有可能报错，接下来是检查

	`pip show torch` 检查

	`python` 进入 Python 交互模式

	`import torchvision` 无报错

	`import torch` 无报错

	`torch.cuda.is_available()` 显示True说明GPU可用

	再输入：`torch.randn(1).cuda()` 显示cuda=0说明安装十分完美

	按下 <kbd>Ctrl</kbd>+<kbd>Z</kbd> 退出python编辑

5. 安装其他包
   
	进入anaconda prompt 的YOLO环境

	`pushd 源码文件夹路径` 进入源码文件夹

	`pip install -e .` 安装剩余包

	`yolo detect predict` 用yolo11n.pt模型预测源码里ultralytics/assets/里的两张图片

6. 安装PyCharm

	PyCharm安装不再展开，只展示配置

	在设置->项目->python解释器->添加解释器->选择现有->类型选择conda->路径选择anaconda的condabin文件夹下的conda路径->重新加载环境->下拉选择YOLO环境

7. 验证脚本
```python
from ultralytics import YOLO

# 加载YOLO11n模型
model = YOLO("yolo11n.pt")

# 执行预测
model.predict(
    source="ultralytics/assets",
    save=True,
    show=False,
)
```

# 三、YOLO推理

1. 预测
![YOLOv11预测结果](YOLOv11预测结果.png "YOLOv11预测结果")

   预测一张图片=预处理+推理+后处理

   `save = True` 默认保存预测结果图片
   `show = True` 默认显示预测结果图片

   [官方关于预测文档](https://docs.ultralytics.com/zh/modes/predict/)

2. 模型

	YOLOv11提供了多种不同规模的模型，以满足不同的性能需求。以下是各模型的详细分类：

	| 模型名称     | 字母标识        | 参数量 | 计算量(FLOPs) | 特点               | 适用场景                           |
	| ------------ | --------------- | ------ | ------------- | ------------------ | ---------------------------------- |
	| **YOLOv11n** | n (nano)        | ~2.6M  | ~6.5G         | 最小最快，精度较低 | 移动端、嵌入式设备、实时性要求极高 |
	| **YOLOv11s** | s (small)       | ~9.4M  | ~21.5G        | 小而快，平衡性好   | 一般应用场景、中等性能需求         |
	| **YOLOv11m** | m (medium)      | ~20.1M | ~68.0G        | 中等规模，精度较高 | 需要较高精度的场景                 |
	| **YOLOv11l** | l (large)       | ~25.3M | ~86.9G        | 大型模型，精度高   | 高精度检测需求                     |
	| **YOLOv11x** | x (extra large) | ~56.9M | ~194.9G       | 最大最慢，精度最高 | 对精度要求极高的场景               |

	任务类型分类

	| 任务类型 | 英文标识 | 说明 | 典型应用 |
	|---------|---------|------|---------|
	| **目标检测** | detect(默认) | 检测物体位置并分类（边界框） | 物体识别、计数、定位 |
	| **实例分割** | segment(seg) | 检测物体并提供像素级掩码 | 精确轮廓提取、图像编辑 |
	| **姿态估计** | pose(pose) | 检测关键点（如人体骨骼） | 动作识别、运动分析 |
	| **图像分类** | classify(cls) | 对整张图像进行分类 | 图像识别、内容筛选 |
	| **旋转检测** | obb(obb) | 检测旋转物体（带角度） | 航拍、文档分析 |

3. 预测选项 [参考文档](https://docs.ultralytics.com/zh/modes/predict/)

# 四、YOLO训练

1. 跑通简单YOLO训练
   - 先排除一个可能的报错：打开此电脑，地址栏中输入`%appdata%`，找到`ultralytics`文件夹，删除`settings.json`文件夹。目的是确保后续自动下载的数据集可以保存到正确的位置
   - 训练代码
	```python
	from ultralytics import YOLO

	if __name__ == "__main__":
		model = YOLO(r"yolo11n.pt")
		model.train(
			data=r"coco8.yaml",
			epochs=10,
			imgsz=640,
			batch=2,
			cache=False,
			workers=0,
		)
	```
	epochs: 训练轮数

2. 理解什么是数据集
   数据集会划分为：训练集、验证集、测试集。训练时有两个进度条，第一个是训练集训练，第二个是验证集验证
	![训练进度图片](训练进度图片.png "训练进度图片")

	测试集不参与训练，训练完后用来评估效果

	训练需要两个东西：
	1. 按一定结构排列的数据集文件夹
	2. 数据集配置文件.yaml文件（脚本里的参数就是数据集配置问价的路径）
   
   怎么看数据标签：
   - 标签里每一行代表一个目标，每一行有5个参数
   - 第一个数字是整数，表示目标类型（.yaml文件里names里定义的）
   - 第二个数字cx是框中心点的横坐标占图片宽度的比例
   - 第三个数字cy是框中心点的纵坐标占图片高的比例
   - 第四个数字w是框的宽度占图片宽度的比例
   - 第五个数字h是框的高度占图片高的比例
	
3. 安装labelimg（数据可视化）
   **labelimg似乎与Python3.11不太兼容，所以单独为其新建一个Python3.8环境**
   ```
   conda create -n labelimg python=3.8
   ```
   运行
   ```
   conda activate labelimg
   ```
   安装labelimg包
   ```
   pip install labelimg
   ```
   运行labelimg
   ```
   labelimg
   ```

   labelimg需要三个路径
   - 图片文件夹
   - 标签文件夹
   - classes.txt（与.yaml里的names很像，只包含类名，必须放在要可视化的标签文件夹里）

   labelimg使用方法：
   进入labelimg环境环境
   运行
   ```
   labelimg 图片文件夹路径 classes.txt路径 标签文件夹路径
   ```
   可以在labelimg里面对标签进行更改，A/D键切换图片

   如何让训练跑的更快（以african_wildlife数据集训练YOLOv11n为例）

   怎么看训练有多快：
   ![训练模型时间查看](训练模型时间查看.png "训练模型时间查看")
   左边是已经花费时间，右边是预估剩余时间

   训练效率
   CPU承担少部分计算
   CUDA承担大部分计算
   内存存储数据配合CPU
   显存存储数据配合CUDA

   在任务管理器里面可以查看相关占用（关闭硬件加速计划就可以看到CUDA占用）

   高效率训练特征

   1. CUDA利用率又高又稳
   2. 所有资源利用率都不到100%（资源利用率达到100%时会触发系统保护机制）

   ![高效率训练图](高效率训练图.png "高效率训练图")

   imgsz=640,
   batch=-1,
   cache=False,
   workers=0,

   1. imgsz：模型训练前都会进行一个缩放操作，比如imgsz=640，图片就会被缩放为640*640，原图宽高比例不变
   
      默认训练流程
      ![默认训练流程](默认训练流程.png "默认训练流程")

      把imgsz设置为320后，CUDA和显存的利用率比之前低了一点，原因是数据量小了，训练时间会变短，imgsz越小，训练越快，imgsz必须是32的倍数，但月低的imgsz会影响训练效果，可以使用一些工具将较低分辨率的图片变得清晰一点，一般保持默认640就行，两种情况除外，一是数据集里的图片尺寸比较大但是目标比较小，二是数据集里的图片尺寸比较小小于640（图片被放大后会变模糊）

   2. batch：在训练的时候如果全部打包投喂就会占用大量显存空间，可以分批打包投喂，拼在一起的图片叫做批次（batch），一个batch里图片的数量叫做批量，batch=2表示批量为2，批量越大，显存占用越多

      将batch修改为2时，训练从37s降到21s
      ![batch修改后速度](batch修改后速度.png "batch修改后速度")

      ![batch对显存占用和训练效率的影响](batch对显存占用和训练效率的影响.png "batch对显存占用和训练效率的影响")

      **小技巧：将batch设置为-1，YOLO会自动找到最适合的batch，这时候就会出现一个autobatch环节**
      
      ![autobatch过程](autobatch过程.png "autobatch过程")

      这里最合适的batch是30，会占用64%的显存

   3. cache：默认cache=False，不使用缓存cache="ram"，使用内存作为缓存
      ![添加硬件细节后的训练流程](添加硬件细节后的训练流程.png "添加硬件细节后的训练流程")

      从硬盘加载数据很费时间，上一批数据已经更新好参数，下一个批次还在从硬件中加载图片，时间就被浪费了

      ![提前加载+缩放后的训练流程](提前加载+缩放后的训练流程.png "提前加载+缩放后的训练流程")

      cache="ram"：将图片提前加载并提前缩放，唯一的缺点是所有缩放后的图片都放在内存里

      缓存：如果一个东西你经常要用，就放在近一点的地方
      
   4. workers：
      打包中的细节：
      1. 随机打包的图片是随机选的，每一轮每一个批次打包的图片都是随机的，目的是增江模型泛化能力，避免过拟合
      2. 在把一个批次的图片拼到一个数据块之前，会随机修改一下（ 放大/缩小、旋转、调色、随机裁剪），这就叫做数据增强

      所以打包是随机的，没办法提前打包，所哟可以多开几个进程来打包

      ![使用wokers后的训练流程](使用wokers后的训练流程.png "使用wokers后的训练流程")

      wokers每+1，内存就要多消耗一倍

      ![wokers对内存占用和训练效率的影响](wokers对内存占用和训练效率的影响.png "wokers对内存占用和训练效率的影响")

4. 如何寻找现成数据集
   1. 是否有现成数据集
   [奶龙数据集](https://universe.roboflow.com/car-recongnition/nailong-fr9w5/dataset/5)

   2. 怎么获取图片
   
   3. 怎么获取标签
   
    没有现成数据集需要手动标注的时候可以尝试半自动标注

   ![半自动标注](半自动标注.png "半自动标注")

   4. 怎么划分数据集
   
   5. 怎么训练自己的模型

    没有现成数据集需要手动标注的时候可以尝试半自动标注

   epochs（训练轮数）应该设置为多少？
   让模型收敛就行
   

5. 如何让训练更快

# 五、YOLO深入验证

1. 如何判断预测结果是否正确

   目标检测领域通常使用IoU算法

   $$IoU = \frac{S_{交集}}{S_{并集}}$$

   通常IoU≥0.5算正确的预测

2. TP（true positive） FP（false positive） FN（false negative）
   TP：预测正确的目标
   FP：预测错误的目标
   FN: 没有被预测到的目标

   预测结果数=TP+FP
   目标数=TP+FN

3. P（precision） R（Recall） F1（F1 score）

   $P=\frac{TP}{TP+FP} =\frac{正确预测}{预测总数}

   精确率高=预测结果里很多都是对的

   $R=\frac{TP}{TP+FN} =\frac{正确预测}{目标总数}$

   召回率高=真实结果里很多都被识别到了

   $F1=\frac{2PR}{P+R}$

4. 推理后处理
   如何去除多余的框
   1. 使用conf（confidence置信度）阈值去掉低概率的框
   2. NMS（非极大值抑制）过滤掉重叠的框，iou用来确定两个框是否重叠
   3. 限制预测结果总数
   默认conf=0.25，iou=0.5，max_det=300

   ![优秀模型P_R_F1曲线](优秀模型P_R_F1曲线.png "优秀模型P_R_F1曲线")

   conf会影响预测结果，那么我们应该将conf设置为多少

   取F1最高时的conf就行

   ![每轮训练中的P_R_mAP50_mAP50-95](每轮训练中的P_R_mAP50_mAP50-95.png "每轮训练中的P_R_mAP50_mAP50-95")

5. PR曲线 mAP50 mAP50-95
   1. PR曲线：同一个conf对应一个点
   
      AP（average precision 平均精度）=PR曲线下的面积

      AP越接近1越优秀

      ![P_R较高时AP图](P_R较高时AP图.png "P_R较高时AP图")

      PR曲线是否靠外，取决于交点高度

      ![P_R较低时AP图](P_R较低时AP图.png "P_R较低时AP图")

      所以想要PR曲线靠外，就需要找到一个conf使得P和R都很高

   2. mAP50（mean average precision 平均平均精度）：
      当IoU=0.5时，AP平均值
   
   3. mAP50-95（mean average precision 50-95）：
      将IoU=0.5-0.95的所有mAP求平均

      ![每轮训练中的P_R_mAP50_mAP50-95](每轮训练中的P_R_mAP50_mAP50-95.png "每轮训练中的P_R_mAP50_mAP50-95")

6. 深入理解
   每次训练时都会将P、R、mAP50、mAP50-95做一次加权平均，得到一个fitness（适应度），我们可以对这四个指标分配不同权重（默认情况下四个指标权重为0.0、0.0、0.1、0.9）,在源码里的ultraytics/utils/metrics.py 第962行

   最好的模型会被保存为best.pt

7. 手动验证各种集
 ```python
from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载训练好的最优模型（使用正斜杠更安全）
    model = YOLO("D:/deeplearning/ultralytics-8.3.163/results/yolo11n/weights/best.pt")
      
    # 2. 开始验证，建议显式指定数据配置文件
    # 如果不填 data，默认会读取训练时保存的配置
   model.val(
      data="D:/your_dataset/your_data_config.yaml",  # 替换为你的数据yaml路径
      split="val",
      batch=16,  # 根据显存大小调整
      save_json=True  # 如果需要用COCO格式评估指标，打开此项
   )
```

      
