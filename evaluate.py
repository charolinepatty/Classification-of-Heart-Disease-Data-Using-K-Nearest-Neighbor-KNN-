import sys

def evaluate(pred_file):
	tp = tn = fp = fn = 0

	with open(pred_file) as f:
		for line in f:
			line = line.strip()
			if not line: continue

			try:
				parts = line.split('\t')
				vals  = parts[1].split(',')
				true  = vals[0].strip()
				pred  = vals[1].strip()

				if   true == '1' and pred == '1': tp += 1
				elif true == '0' and pred == '0': tn += 1
				elif true == '0' and pred == '1': fp += 1
				elif true == '1' and pred == '0': fn += 1
			except: continue

	total     = tp + tn + fp + fn
	accuracy  = (tp + tn) / total                  if total else 0
	precision = tp / (tp + fp)                     if (tp + fp) else 0
	recall    = tp / (tp + fn)                     if (tp + fn) else 0
	f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

	print('=' * 42)
	print('       EVALUASI MODEL KNN (K=5)')
	print('=' * 42)
	print(f' Total sampel test  : {total}')
	print(f' True Positives     : {tp}')
	print(f' True Negatives     : {tn}')
	print(f' False Positives    : {fp}')
	print(f' False Negatives    : {fn}')
	print('-' * 42)
	print(f' Accuracy           : {accuracy:.4f}   ({accuracy * 100:.1f}%)')
	print(f' Precision          : {precision:.4f}   ({precision * 100:.1f}%)')
	print(f' Recall             : {recall:.4f}   ({recall * 100:.1f}%)')
	print(f' F1-Score           : {f1:.4f}   ({f1 * 100:.1f}%)')
	print('=' * 42)
	print()
	print('         CONFUSION MATRIX')
	print(f'              Pred=0   Pred=1')
	print(f' True=0  :  {tn:<6}   {fp}')
	print(f' True=1  :  {fn:<6}   {tp}')
	print('=' * 42)

if __name__ == '__main__':
	evaluate(sys.argv[1])
