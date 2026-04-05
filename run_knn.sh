#!/bin/bash
# run_knn.sh --- KNN MapReduce untuk dataset Heart Disease

LOCAL_DIR="/home/charolinemp/KNN"
STREAMING_JAR="$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.4.0.jar"
HDFS_INPUT="/knn/input"
HDFS_OUTPUT="/knn/output"

echo "==================================="
echo "  KNN MapReduce --- Heart Disease  "
echo "==================================="

# Cek koneksi HDFS
echo "[1 / 4] Mengecek koneksi HDFS..."
hadoop fs -ls / >/dev/null 2>&1
if [ $? -ne 0 ]; then
	echo "ERROR: Tidak dapat terhubung ke HDFS!"
	exit 1
fi

# Bersihkan output lama
echo "[1 / 4] Membersihkan output lama..."
hadoop fs -rm -r -f /knn/output 2>/dev/null

# Buat direktori input
echo "[1 / 4] Membuat direktori di HDFS..."
hadoop fs -mkdir -p /knn/input

# Upload data training ke HDFS
echo "[1 / 4] Upload data ke HDFS..."
hadoop fs -put -f "$LOCAL_DIR/train_data.txt" "$HDFS_INPUT"

echo "Upload selesai."
echo ""

# PHASE: KNN (hitung jarak + voting)
echo "[2 / 4] Phase: KNN MapReduce..."
echo ""

cd "$LOCAL_DIR" || exit 

hadoop jar "$STREAMING_JAR" \
	-files "knn_mapper.py,knn_reducer.py,test_data.txt" \
	-mapper "python3 knn_mapper.py" \
	-reducer "python3 knn_reducer.py" \
	-input "$HDFS_INPUT/train_data.txt" \
	-output "$HDFS_OUTPUT/prediction"

if [ $? -ne 0 ]; then
	echo "ERROR: Phase KNN gagal!"
	exit 1
fi

echo "KNN selesai."
echo ""

# Download hasil prediksi
echo "[3 / 4] Download hasil prediksi..."
hadoop fs -getmerge "$HDFS_OUTPUT/prediction" "$LOCAL_DIR/prediction.txt"

if [ ! -f "$LOCAL_DIR/prediction.txt" ]; then
	echo "ERROR: Prediksi gagal didownload!"
	exit 1
fi

echo "Prediksi berhasil didownload."
echo ""

# Evaluasi
echo "[4 / 4] Evaluasi..."
echo ""
echo "==================================="
python3 "$LOCAL_DIR/evaluate.py" "$LOCAL_DIR/prediction.txt"

echo ""
echo "==================================="
echo "Selesai!"
echo "==================================="
