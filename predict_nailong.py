# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
NaiLong 目标检测预测脚本
支持图片和视频预测
"""

from ultralytics import YOLO
import argparse
from pathlib import Path


def predict_image(model_path, image_path, save_dir=None, conf=0.25, iou=0.7, imgsz=640):
    """
    使用训练好的模型预测单张图片或文件夹中的所有图片
    
    Args:
        model_path (str): 模型权重文件路径
        image_path (str): 图片或图片文件夹路径
        save_dir (str, optional): 结果保存目录
        conf (float): 置信度阈值
        iou (float): NMS IoU 阈值
        imgsz (int): 输入图像尺寸
    """
    # 加载模型
    print(f"正在加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 执行预测
    print(f"正在预测: {image_path}")
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=True,
        save_dir=save_dir,
        show=False,  # 设置为 True 可以实时显示结果
        line_width=None,  # 自动调整线条宽度
    )
    
    # 打印预测结果
    for result in results:
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            print(f"\n检测到 {len(boxes)} 个目标:")
            for i, box in enumerate(boxes):
                cls = int(box.cls[0])
                conf_score = float(box.conf[0])
                class_name = model.names[cls]
                print(f"  目标 {i+1}: {class_name}, 置信度: {conf_score:.2f}")
        else:
            print("\n未检测到目标")
    
    print(f"\n预测完成！结果已保存到: {results[0].save_dir}")
    return results


def predict_video(model_path, video_path, save_dir=None, conf=0.25, iou=0.7, imgsz=640, show=False):
    """
    使用训练好的模型预测视频
    
    Args:
        model_path (str): 模型权重文件路径
        video_path (str): 视频文件路径
        save_dir (str, optional): 结果保存目录
        conf (float): 置信度阈值
        iou (float): NMS IoU 阈值
        imgsz (int): 输入图像尺寸
        show (bool): 是否实时显示预测结果
    """
    # 加载模型
    print(f"正在加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 执行预测
    print(f"正在预测视频: {video_path}")
    results = model.predict(
        source=video_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=True,
        save_dir=save_dir,
        show=show,  # 实时显示
        stream=True,  # 流式处理，节省内存
        line_width=None,
    )
    
    # 处理每一帧的结果
    frame_count = 0
    for result in results:
        frame_count += 1
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            print(f"\r帧 {frame_count}: 检测到 {len(boxes)} 个目标", end="")
        else:
            print(f"\r帧 {frame_count}: 未检测到目标", end="")
    
    print(f"\n\n视频预测完成！共处理 {frame_count} 帧")
    print(f"结果已保存到: {result.save_dir}")
    return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='NaiLong 目标检测预测工具')
    parser.add_argument('--model', type=str, 
                        default=r'D:\HSC_Study\deeplearning\ultralytics-8.4.33\runs\detect\train2\weights\best.pt',
                        help='模型权重文件路径')
    parser.add_argument('--source', type=str, required=True,
                        help='预测源：图片路径、视频路径或文件夹路径')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='结果保存目录（可选）')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值 (默认: 0.25)')
    parser.add_argument('--iou', type=float, default=0.7,
                        help='NMS IoU 阈值 (默认: 0.7)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像尺寸 (默认: 640)')
    parser.add_argument('--show', action='store_true',
                        help='是否实时显示预测结果（仅视频）')
    
    args = parser.parse_args()
    
    # 检查模型文件是否存在
    if not Path(args.model).exists():
        print(f"错误: 模型文件不存在: {args.model}")
        return
    
    # 检查预测源是否存在
    if not Path(args.source).exists():
        print(f"错误: 预测源不存在: {args.source}")
        return
    
    # 判断是图片还是视频
    source_path = Path(args.source)
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
    
    if source_path.is_file() and source_path.suffix.lower() in video_extensions:
        # 视频预测
        predict_video(
            model_path=args.model,
            video_path=args.source,
            save_dir=args.save_dir,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            show=args.show
        )
    else:
        # 图片预测
        predict_image(
            model_path=args.model,
            image_path=args.source,
            save_dir=args.save_dir,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz
        )


if __name__ == '__main__':
    main()
