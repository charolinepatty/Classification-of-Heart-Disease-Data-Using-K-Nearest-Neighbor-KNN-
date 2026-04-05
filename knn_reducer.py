import sys

K = 5

def majority_vote(candidates):
	candidates.sort(key=lambda x: x[0])  # Sort by distance
	k_nearest = candidates[:K]

	votes = {}
	for _, label in k_nearest:
		votes[label] = votes.get(label, 0) + 1

	return max(votes, key=votes.get)

def flush(test_id, true_label, candidates):
	if test_id is None: return
	pred = majority_vote(candidates)
	print(f'{test_id}\t{true_label},{pred}')

def main():
	current_id = None
	true_label = None
	candidates = []

	for line in sys.stdin:
		line = line.strip()
		if not line: continue

		try:
			test_id, rest = line.split('\t')
			parts       = rest.split(',')
			dist        = float(parts[0])
			train_label = parts[1].strip()
			true_lbl    = parts[2].strip()
		except: continue

		if test_id != current_id:
			flush(current_id, true_label, candidates)
			current_id = test_id
			true_label = true_lbl
			candidates = []

		candidates.append((dist, train_label))

	flush(current_id, true_label, candidates)

if __name__ == '__main__': main()
