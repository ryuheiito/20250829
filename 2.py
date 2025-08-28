import pandas as pd
import os

# input.csvからCarIDを取得してファイル名を動的に決定
input_csv_path = 'input/input.csv'
df_input = pd.read_csv(input_csv_path, encoding='shift_jis')
car_id_safe = df_input.iloc[0]['対象拠点名'].replace(' ', '_').replace('/', '_')

# ファイルパスを動的に作成
car_pool_file_path = f'output/car_pool_with_mesh_id_{car_id_safe}_v1.3.csv'
sample_mesh_file_path = 'input/sample_mesh_data.csv'
output_dir = 'output'
output_file_path = os.path.join(
    output_dir,
    f'car_pool_with_average_hail_frequency_{car_id_safe}_v1.3.csv'
)

# データを読み込み
car_pool_data = pd.read_csv(car_pool_file_path, encoding='shift_jis')
sample_mesh_data = pd.read_csv(sample_mesh_file_path, encoding='shift_jis')

# カラム名のリネーム
sample_mesh_data.rename(columns={'id': 'mesh_id'}, inplace=True)
sample_mesh_data.rename(
    columns={'平均頻度(1年平均降雹回数)': 'average_hail_frequency_per_year'},
    inplace=True
)

# 必要なカラムで結合
merged_data = pd.merge(
    car_pool_data,
    sample_mesh_data[['mesh_id', 'average_hail_frequency_per_year']],
    on='mesh_id',
    how='left'
)

# 出力ディレクトリの作成
os.makedirs(output_dir, exist_ok=True)

# 結果を出力
merged_data.to_csv(output_file_path, index=False, encoding='shift_jis')

print(f"Processing complete. The file has been saved at: {output_file_path}")
