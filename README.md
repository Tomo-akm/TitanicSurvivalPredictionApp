# Titanic Survival Predictor

タイタニック号の乗客データから生存確率を予測する機械学習アプリケーションです。Streamlitを使用したインタラクティブなUIで、パラメーターを調整して予測結果を確認できます。

## 機能

- Random Forestを使用した生存予測モデル
- インタラクティブなパラメーター調整UI
- リアルタイム予測
- 特徴量の重要度表示
- 予測確率の可視化

## 必要要件

- Docker
- Docker Compose

## 使い方

### 1. Docker Composeで起動（推奨）

```bash
docker-compose up --build
```

### 2. Dockerで起動

```bash
# Dockerイメージをビルド
docker build -t titanic-predictor .

# コンテナを起動
docker run -p 8501:8501 titanic-predictor
```

### 3. ローカル環境で起動（Dockerなし）

```bash
# 依存パッケージのインストール
pip install -r requirements.txt

# アプリの起動
streamlit run app.py
```

## アクセス

ブラウザで以下のURLにアクセス：
```
http://localhost:8501
```

## 使用技術

- **Streamlit**: Webアプリケーションフレームワーク
- **scikit-learn**: 機械学習ライブラリ（Random Forest）
- **pandas**: データ処理
- **seaborn**: データセットとビジュアライゼーション
- **matplotlib**: グラフ描画
- **Docker**: コンテナ化

## パラメーター説明

- **Passenger Class**: 客室クラス（1等、2等、3等）
- **Sex**: 性別
- **Age**: 年齢
- **Siblings/Spouses**: 同乗している兄弟姉妹/配偶者の数
- **Parents/Children**: 同乗している親/子供の数
- **Fare**: 運賃（ポンド）
- **Port of Embarkation**: 乗船港（C=シェルブール、Q=クイーンズタウン、S=サウサンプトン）

## ライセンス

MIT
