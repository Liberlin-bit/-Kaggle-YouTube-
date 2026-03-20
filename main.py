import argparse
import sys
import json

from pipeline.pipeline import DecisionPipeline


def load_config(config_path='config/settings.json'):
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"配置文件 {config_path} 未找到，使用默认配置")
        return None


def run_prediction_mode(pipeline, args):
    if args.predict:
        features_str = args.predict
        try:
            features_dict = json.loads(features_str)
        except json.JSONDecodeError:
            print(f"错误: 无效的JSON格式: {features_str}")
            return
        
        print("\n" + "=" * 60)
        print("【视频播放量预测】")
        print("=" * 60)
        print("\n输入特征:")
        for k, v in features_dict.items():
            print(f"  • {k}: {v}")
        
        result = pipeline.predict(features_dict)
        
        if 'error' in result:
            print(f"\n错误: {result['error']}")
            return
        
        print("\n" + "-" * 40)
        print("【预测结果】")
        print("-" * 40)
        print(f"  预测播放量: {result['formatted']}")
        print(f"  模型R²分数: {result['model_info']['r2_score']:.3f}")
        print(f"  模型质量: {result['model_info']['quality']}")
        print("\n" + "=" * 60)
    
    if args.evaluate:
        print("\n" + "=" * 60)
        print("【模型评估】")
        print("=" * 60)
        
        eval_result = pipeline.evaluate()
        
        if 'error' in eval_result:
            print(f"\n错误: {eval_result['error']}")
            return
        
        print(f"\n  测试样本数: {eval_result['n_test_samples']}")
        print(f"  R²分数: {eval_result['r2_score']:.3f}")
        print(f"  平均绝对误差: {eval_result['formatted_mae']}")
        print(f"  平均百分比误差: {eval_result['mape_percent']:.1f}%")
        print(f"  模型质量: {eval_result['quality']}")
        print(f"\n  评估摘要: {eval_result['summary']}")
        print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='YouTube视频数据驱动的可解释智能决策系统'
    )
    
    parser.add_argument(
        '--data', '-d',
        type=str,
        default='data/datasets/youtube_trending_videos_global.csv',
        help='数据文件路径'
    )
    
    parser.add_argument(
        '--sample', '-s',
        type=int,
        default=2000,
        help='采样数量 (默认: 2000)'
    )
    
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='跳过LLM分析'
    )
    
    parser.add_argument(
        '--save', '-o',
        type=str,
        default='output/results.json',
        help='输出文件路径'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/settings.json',
        help='配置文件路径'
    )
    
    parser.add_argument(
        '--predict', '-p',
        type=str,
        default=None,
        help='预测模式：输入视频特征JSON，预测播放量。例如: \'{"hour": 18, "duration": 600, "category": 1}\''
    )
    
    parser.add_argument(
        '--evaluate', '-e',
        action='store_true',
        help='评估模式：在测试集上评估模型性能'
    )
    
    args = parser.parse_args()
    
    print("初始化决策系统...")
    config = load_config(args.config)
    
    pipeline = DecisionPipeline(config=config)
    
    try:
        if args.predict or args.evaluate:
            print("\n[Step 1/2] 训练模型...")
            pipeline.run(
                data_path=args.data,
                sample_size=args.sample,
                use_llm=False
            )
            
            print("\n[Step 2/2] 执行任务...")
            run_prediction_mode(pipeline, args)
        else:
            results = pipeline.run(
                data_path=args.data,
                sample_size=args.sample,
                use_llm=not args.no_llm
            )
            
            pipeline.print_summary()
            
            if args.save:
                pipeline.save_results(args.save)
            
            print("\n分析完成！")
        
    except KeyboardInterrupt:
        print("\n用户中断执行")
        sys.exit(0)
    except Exception as e:
        print(f"\n执行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
