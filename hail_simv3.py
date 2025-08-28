import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import norm

# -------------------------------
# 設定
# -------------------------------

# ファイルパス
input_csv_path = "input/input.csv"
car_pool_file_template = "output/car_pool_with_average_hail_frequency_{}_v1.3.csv"
damage_function_file = "被害関数/damage_function_check.csv"

output_file_template = "output/car_pool_simulation_results_{}_v1.3.csv"
annual_losses_output_file_template = "output/car_pool_annual_losses_{}_v1.3.csv"

# 雹サイズ分布のパラメータ
mean_hail_size = 0.795
variance_hail_size = 1.61
num_years = 100000

# -------------------------------
# 雹サイズ分布を作成
# -------------------------------

def create_hail_pdf(mean, variance, num_points=500):
    hail_sizes = np.linspace(
        max(0, mean - 3 * np.sqrt(variance)),
        mean + 3 * np.sqrt(variance),
        num_points
    )
    pdf_values = norm.pdf(hail_sizes, loc=mean, scale=np.sqrt(variance))
    pdf_values /= np.sum(pdf_values)
    return hail_sizes, pdf_values

# -------------------------------
# EDRを取得する関数
# -------------------------------

def get_edr(hail_size_cm, damage_function_df):
    edr = np.interp(
        hail_size_cm,
        damage_function_df['雹径(cm)'].values,
        damage_function_df['期待損害率(%)'].values,
        left=0,
        right=damage_function_df['期待損害率(%)'].values[-1]
    )
    return edr / 100  # [%] → [率]

# -------------------------------
# メイン計算
# -------------------------------

def monte_carlo_car_pool_damage():
    np.random.seed(42)

    # 拠点名取得
    df_input = pd.read_csv(input_csv_path, encoding='shift_jis')
    car_id = df_input.iloc[0]['対象拠点名']
    car_id_safe = car_id.replace(' ', '_').replace('/', '_')

    # ファイル名生成
    car_pool_file = car_pool_file_template.format(car_id_safe)
    output_file = output_file_template.format(car_id_safe)
    annual_losses_output_file = annual_losses_output_file_template.format(car_id_safe)

    # データ読み込み
    car_pool_df = pd.read_csv(car_pool_file, encoding='shift_jis')
    damage_function_df = pd.read_csv(damage_function_file, encoding='shift_jis')

    hail_sizes, pdf_values = create_hail_pdf(mean_hail_size, variance_hail_size)

    simulation_results = []
    annual_losses_results = []

    # 車両単位ループ
    for idx, row in tqdm(car_pool_df.iterrows(), total=len(car_pool_df), desc="車両処理中"):
        car_id = row['CarID']
        frequency = row['average_hail_frequency_per_year']
        car_cost = row['Cost']

        np.random.seed(42 + idx)

        annual_losses = []

        for year in tqdm(range(1, num_years + 1), desc=f"{car_id}シミュレーション中", leave=False):
            num_hail_events = np.random.poisson(frequency)
            max_loss = 0
            hail_sizes_this_year = []

            for _ in range(num_hail_events):
                hail_size_sampled = np.random.choice(hail_sizes, p=pdf_values)
                hail_sizes_this_year.append(str(round(hail_size_sampled, 2)))

                # 新しい被害関数を使う
                damage_rate = get_edr(hail_size_sampled, damage_function_df)
                loss = damage_rate * car_cost

                if loss > max_loss:
                    max_loss = loss

            annual_losses.append(max_loss)

            annual_losses_results.append({
                "CarID": car_id,
                "Year": year,
                "Loss": max_loss,
                "Hail Sizes": ", ".join(hail_sizes_this_year) if hail_sizes_this_year else ""
            })

        # PML算出
        loss_dict = {}
        for period, percentile in zip(["10", "50", "100", "475"], [90, 98, 99, 99.7895]):
            pml = np.percentile(annual_losses, percentile)
            pml_percent = (pml / car_cost) * 100 if car_cost else 0
            loss_dict[f"{period}-Year Loss"] = pml
            loss_dict[f"{period}-Year Loss (%)"] = pml_percent

        simulation_results.append({
            "CarID": car_id,
            "Car Cost": car_cost,
            **loss_dict
        })

    # CSV保存
    pd.DataFrame(simulation_results).to_csv(output_file, index=False, encoding='shift_jis')
    pd.DataFrame(annual_losses_results).to_csv(annual_losses_output_file, index=False, encoding='shift_jis')

    print("計算完了！")

# -------------------------------
# 実行
# -------------------------------

if __name__ == "__main__":
    monte_carlo_car_pool_damage()
