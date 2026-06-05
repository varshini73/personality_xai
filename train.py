# train.py
from src.train import train_model

if __name__ == '__main__':
    acc, metrics = train_model(use_hf=True)

    summary = metrics.get('_summary', {})
    print(f"\n{'='*55}")
    print(f"  FINAL RESULTS")
    print(f"  Classification Accuracy : {acc*100:.2f}")
    if summary.get('avg_rmse'):
        print(f"  Average RMSE (Big Five) : {summary['avg_rmse']:.4f}")
        print(f"  Average R²   (Big Five) : {summary['avg_r2']:.4f}")
    print(f"{'='*55}")
    print("\nNow run: python app.py")