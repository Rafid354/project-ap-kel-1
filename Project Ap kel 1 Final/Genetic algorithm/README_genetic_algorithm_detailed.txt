Paket Genetic Algorithm Detailed

Isi ZIP:
- genetic_algorithm_detailed.py
- dataset_penjadwalan_25PAP/ untuk menjalankan program
- output/jadwal_optimal.csv
- output/konvergensi_ga.csv
- output/ringkasan_pengujian_ga.csv
- output/detail_kandidat_ditolak_ga.csv
- output/ringkasan_hasil.txt

Program memakai Python 3 dan pustaka standar Python.
Ekstrak ZIP, masuk ke folder outputs, lalu jalankan:
python genetic_algorithm_detailed.py

Program menulis jadwal, riwayat konvergensi, ringkasan pengujian,
dan detail kombinasi kapasitas yang disaring serta konflik yang ditemukan
ketika kromosom dievaluasi. Genetic Algorithm memberi penalti fitness pada
kromosom yang melanggar; ia tidak menolak tiap kromosom secara langsung.

Pengujian aktual dengan dataset yang disertakan menghasilkan jadwal 25/25
kelas, cost terbaik 0, dan nol pelanggaran pada validasi akhir.
