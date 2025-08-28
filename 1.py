import os
import pandas as pd
import geopandas as gpd
from shapely import wkt
from shapely.geometry import Point

def load_mesh_data(mesh_data_path: str, encoding: str = 'shift_jis') -> gpd.GeoDataFrame:
    if not os.path.exists(mesh_data_path):
        raise FileNotFoundError(f"メッシュデータファイルが見つかりません: {mesh_data_path}")

    mesh_data = pd.read_csv(mesh_data_path, encoding=encoding)
    mesh_data["geometry"] = mesh_data["WKT"].apply(wkt.loads)
    mesh_gdf = gpd.GeoDataFrame(mesh_data, geometry="geometry")
    return mesh_gdf

def main():
    # input.csv の読み込み
    input_csv_path = "input/input.csv"
    df_input = pd.read_csv(input_csv_path, encoding="shift_jis")

    # カラム名を英語にリネーム
    df_input.rename(columns={
        '対象拠点名': 'CarID',
        '緯度': 'lat',
        '経度': 'lon',
        '車両価格': 'Cost'
    }, inplace=True)

    # GeoDataFrame 化
    df_input["geometry"] = df_input.apply(
        lambda row: Point(row["lon"], row["lat"]), axis=1
    )
    car_gdf = gpd.GeoDataFrame(df_input, geometry="geometry")

    # メッシュデータ読込 & 空間結合
    mesh_data_path = "input/sample_mesh_data.csv"
    mesh_gdf = load_mesh_data(mesh_data_path, encoding="shift_jis")
    result = gpd.sjoin(car_gdf, mesh_gdf, how="left", predicate="within")
    result.rename(columns={"id": "mesh_id"}, inplace=True)

    # 出力カラムの選定
    output_columns = [
        "mesh_id", "CarID", "lat", "lon", "Cost"
    ]
    output_df = result[output_columns].copy()

    # 出力
    output_folder = "output"
    os.makedirs(output_folder, exist_ok=True)

    # CarID をファイル名に使う
    car_id_safe = df_input.iloc[0]['CarID'].replace(' ', '_').replace('/', '_')

    output_file_path = os.path.join(
        output_folder, f"car_pool_with_mesh_id_{car_id_safe}_v1.3.csv"
    )
    output_df.to_csv(output_file_path, index=False, encoding="shift_jis")

    print(f"結果が {output_file_path} に保存されました。")

if __name__ == "__main__":
    main()
