# Preprocessing Data Heart Disease untuk KNN
# - Feature selection berdasarkan Mutual Information
# - Normalisasi Min-Max
# - Split train/test

import sys
import random
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

# Daftar semua fitur dalam dataset
FEATURE_NAMES = [
	'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
	'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]


def preprocess(input_file, train_ratio=0.8, seed=42, mi_threshold=0.1):
	"""
	Preprocessing dataset heart disease:
	1. Feature selection berdasarkan Mutual Information terhadap target
	2. Normalisasi min-max
	3. Split data menjadi train dan test
	4. Simpan ke file txt untuk digunakan oleh MapReduce KNN

	Parameters:
		input_file   : path ke file CSV dataset
		train_ratio  : rasio data training (default 80%)
		seed         : random seed untuk reproduksi hasil
		mi_threshold : batas minimum skor Mutual Information agar fitur terpilih (default 0.01)
	"""
	random.seed(seed)

	# ===== 1. BACA DATASET =====
	df = pd.read_csv(input_file)

	# Validasi: pastikan kolom 'target' ada
	if 'target' not in df.columns:
		print('ERROR: Kolom "target" tidak ditemukan dalam dataset!')
		sys.exit(1)

	# Validasi: pastikan target hanya berisi 0 dan 1
	df = df[df['target'].isin([0, 1])]
	if df.empty:
		print('ERROR: Tidak ada data valid (target harus 0 atau 1)!')
		sys.exit(1)

	# ===== 2. FEATURE SELECTION (Mutual Information) =====
	# Mutual Information mengukur seberapa banyak informasi yang dibagi
	# antara fitur dan target. Kelebihannya dibanding Korelasi Pearson:
	#   - Tidak mengasumsikan hubungan linear
	#   - Cocok untuk fitur kategorikal maupun numerik
	#   - Menangkap hubungan non-linear yang Pearson tidak bisa deteksi

	X = df[FEATURE_NAMES]
	y = df['target']

	# Hitung skor Mutual Information tiap fitur terhadap target
	# discrete_features: tandai fitur mana yang kategorikal/diskrit
	# supaya MI dihitung dengan metode yang tepat untuk tipe datanya
	discrete_mask = [
		False,  # age       -> numerik kontinu
		True,   # sex       -> biner (0/1)
		True,   # cp        -> kategorikal (0/1/2/3)
		False,  # trestbps  -> numerik kontinu
		False,  # chol      -> numerik kontinu
		True,   # fbs       -> biner (0/1)
		True,   # restecg   -> kategorikal (0/1/2)
		False,  # thalach   -> numerik kontinu
		True,   # exang     -> biner (0/1)
		False,  # oldpeak   -> numerik kontinu
		True,   # slope     -> kategorikal (0/1/2)
		True,   # ca        -> kategorikal (0/1/2/3)
		True,   # thal      -> kategorikal (1/2/3)
	]

	mi_scores = mutual_info_classif(
		X, y,
		discrete_features=discrete_mask,
		random_state=seed
	)

	# Buat Series untuk kemudahan akses
	mi_series = pd.Series(mi_scores, index=FEATURE_NAMES)

	print("\n=== Skor Mutual Information tiap fitur terhadap target ===")
	print(mi_series.sort_values(ascending=False).to_string())

	# Seleksi fitur: ambil yang skor MI >= threshold
	selected_features = [f for f in FEATURE_NAMES if mi_series[f] >= mi_threshold]
	dropped_features  = [f for f in FEATURE_NAMES if mi_series[f] <  mi_threshold]

	print(f"\nThreshold MI : {mi_threshold}")
	print(f"Fitur terpilih ({len(selected_features)}): {selected_features}")
	if dropped_features:
		print(f"Fitur dibuang  ({len(dropped_features)}): {dropped_features}")
		for name in dropped_features:
			print(f"  - {name}: MI = {mi_series[name]:.4f} (di bawah threshold)")

	if not selected_features:
		print('ERROR: Tidak ada fitur yang lolos seleksi! Coba turunkan threshold.')
		sys.exit(1)

	# ===== 3. AMBIL DATA FITUR TERPILIH =====
	features_df = df[selected_features].values  # array numpy
	labels = df['target'].values

	num_features = len(selected_features)

	# ===== 4. NORMALISASI MIN-MAX =====
	# Hitung min dan max tiap fitur
	mins = [features_df[:, i].min() for i in range(num_features)]
	maxs = [features_df[:, i].max() for i in range(num_features)]

	def normalize(feature_values):
		"""Normalisasi min-max: (value - min) / (max - min), hasil dalam rentang [0, 1]"""
		result = []
		for i, val in enumerate(feature_values):
			range_val = maxs[i] - mins[i]
			result.append((val - mins[i]) / range_val if range_val != 0 else 0.0)
		return result

	# Gabungkan label + fitur yang sudah dinormalisasi
	records = []
	for idx in range(len(labels)):
		label = str(int(labels[idx]))
		feat = normalize(features_df[idx].tolist())
		records.append((label, feat))

	# ===== 5. SHUFFLE & SPLIT TRAIN/TEST =====
	random.shuffle(records)
	split_point = int(len(records) * train_ratio)
	train = records[:split_point]
	test  = records[split_point:]

	# ===== 6. SIMPAN OUTPUT =====

	# train_data.txt -> format: label,fitur1,fitur2,...,fiturN
	with open('train_data.txt', 'w') as f:
		for label, feat in train:
			feat_str = ','.join(f'{v:.6f}' for v in feat)
			f.write(f'{label},{feat_str}\n')

	# test_data.txt -> format: id,label,fitur1,fitur2,...,fiturN
	with open('test_data.txt', 'w') as f:
		for i, (label, feat) in enumerate(test):
			feat_str = ','.join(f'{v:.6f}' for v in feat)
			f.write(f'{i},{label},{feat_str}\n')

	# norm_params.txt -> parameter normalisasi + skor MI untuk referensi
	with open('norm_params.txt', 'w') as f:
		f.write('feature,min,max,mi_score\n')
		for i, name in enumerate(selected_features):
			f.write(f'{name},{mins[i]},{maxs[i]},{mi_series[name]:.4f}\n')

	# ===== 7. RINGKASAN =====
	print(f'\nTotal data : {len(records)}')
	print(f'Train      : {len(train)}')
	print(f'Test       : {len(test)}')
	print(f'Jumlah fitur (setelah seleksi): {num_features}')


if __name__ == '__main__':
	if len(sys.argv) < 2:
		print('Penggunaan: python3 preprocess.py <file_csv>')
		print('Contoh    : python3 preprocess.py heart.csv')
		sys.exit(1)

	preprocess(sys.argv[1])
