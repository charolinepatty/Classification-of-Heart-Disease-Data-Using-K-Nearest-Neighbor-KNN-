import sys, os, math

K = 5

def load_test_data(test_file='test_data.txt'):
	test_points = []
	paths = [test_file, os.path.join(os.getcwd(), test_file)]

	for path in paths:
		if os.path.exists(path):
			with open(path) as f:
				for line in f:
					line = line.strip()
					if not line: continue
					parts = line.split(',')
					if len(parts) < 3: continue
					test_id    = parts[0].strip()
					true_label = parts[1].strip()
					features   = [float(x) for x in parts[2:]]
					test_points.append((test_id, true_label, features))
			return test_points

	raise FileNotFoundError('test_data.txt tidak ditemukan!')

def euclidean(a, b):
	return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def main():
	# Load semua test points
	test_points = load_test_data()

	# Setiap baris stdin adalah satu titik training
	for line in sys.stdin:
		line = line.strip()
		if not line: continue

		parts = line.split(',')
		if len(parts) < 2: continue

		train_label = parts[0].strip()
		train_feat  = [float(x) for x in parts[1:]]

		# Hitung jarak ke setiap test point
		for test_id, true_label, test_feat in test_points:
			dist = euclidean(train_feat, test_feat)
			print(f'{test_id}\t{dist:.6f},{train_label},{true_label}')

if __name__ == '__main__': main()
