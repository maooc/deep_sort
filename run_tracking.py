import argparse
import numpy as np
import cv2
from deep_sort import YOLOv8DeepSORT, TrackInterpolator


def main():
    parser = argparse.ArgumentParser(description='DeepSORT with YOLOv8')
    parser.add_argument('--source', type=str, required=True,
                       help='视频路径或摄像头ID (0, 1, ...)')
    parser.add_argument('--output', type=str, default=None,
                       help='输出视频路径')
    parser.add_argument('--yolo-model', type=str, default='yolov8n.pt',
                       help='YOLOv8模型路径')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='检测置信度阈值')
    parser.add_argument('--max-age', type=int, default=30,
                       help='轨迹最大丢失帧数')
    parser.add_argument('--max-cosine-dist', type=float, default=0.3,
                       help='余弦距离阈值')
    parser.add_argument('--ema-alpha', type=float, default=0.9,
                       help='EMA特征更新系数')
    parser.add_argument('--classes', type=int, nargs='+', default=None,
                       help='要检测的类别ID')
    parser.add_argument('--show', action='store_true',
                       help='显示实时跟踪结果')
    parser.add_argument('--save-results', action='store_true',
                       help='保存跟踪结果到文件')
    parser.add_argument('--results-path', type=str, default='results.txt',
                       help='跟踪结果保存路径')
    parser.add_argument('--interpolate', action='store_true',
                       help='启用轨迹插值')
    parser.add_argument('--smooth', action='store_true',
                       help='启用轨迹平滑')
    parser.add_argument('--max-gap', type=int, default=30,
                       help='最大插值间隔帧数')
    
    args = parser.parse_args()
    
    tracker = YOLOv8DeepSORT(
        yolo_model=args.yolo_model,
        conf_threshold=args.conf,
        max_age=args.max_age,
        max_cosine_distance=args.max_cosine_dist,
        ema_alpha=args.ema_alpha,
        classes=args.classes
    )
    
    if args.source.isdigit():
        source = int(args.source)
    else:
        source = args.source
    
    results = tracker.process_video(
        video_path=source,
        output_path=args.output,
        show=args.show,
        save_results=True,
        results_path=args.results_path if args.save_results else None
    )
    
    if args.interpolate or args.smooth:
        interpolator = TrackInterpolator(max_gap=args.max_gap)
        processed_results = interpolator.post_process(
            results, 
            interpolate=args.interpolate,
            smooth=args.smooth
        )
        
        if args.save_results:
            output_path = args.results_path.replace('.txt', '_processed.txt')
            np.savetxt(output_path, np.array(processed_results), 
                      delimiter=',', fmt='%f')
            print(f"处理后的结果已保存到: {output_path}")
    
    print(f"处理完成，共处理 {len(results)} 个检测")


if __name__ == '__main__':
    main()
