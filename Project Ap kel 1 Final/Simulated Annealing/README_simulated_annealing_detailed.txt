Paket Simulated Annealing Detailed

Isi:
- simulated_annealing_detailed.py
- dataset_penjadwalan_25PAP/ (dataset CSV untuk menjalankan ulang)
- hasil_simulated_annealing_25_kelas.csv
- ringkasan_pengujian_simulated_annealing.csv
- detail_kandidat_ditolak_simulated_annealing.csv

Persiapan: Python 3 dan pandas (python -m pip install pandas).
Ekstrak ZIP, masuk ke folder outputs, lalu jalankan:
python simulated_annealing_detailed.py

Program akan menulis ulang tiga CSV hasil di folder yang sama dengan skrip.
CSV detail mencatat kombinasi ruangan yang tersaring karena kapasitas
dan proposal tetangga yang benar-benar ditolak oleh kriteria Metropolis,
termasuk cost sebelum/sesudah serta konflik yang terdeteksi.

Pengujian pada dataset yang disertakan menghasilkan jadwal 25 dari 25 kelas,
cost terbaik 0, dan nol pelanggaran validasi akhir.
