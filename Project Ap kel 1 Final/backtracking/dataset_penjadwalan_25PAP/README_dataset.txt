DATASET PENJADWALAN KULIAH - SUBSET 25 KELAS
Dibuat agar sesuai dengan pengaturan MAX_SECTIONS = 25 pada program penjadwalan_3_algoritma.py.

Ringkasan:
- Jumlah kelas paralel: 25
- Jumlah mata kuliah yang terwakili: 3
- Jumlah mahasiswa unik yang terlibat: 976
- Jumlah anggota kelas (baris section_students): 1090
- Jumlah relasi mahasiswa-mata kuliah unik: 1090
- Jumlah ruangan kandidat: 30
- Jumlah timeslot valid kandidat: 56
- Ukuran kelas terkecil: 41
- Ukuran kelas terbesar: 45

Isi folder:
- sections.csv: tepat 25 kelas yang dipakai program.
- section_students.csv: mahasiswa yang berada di 25 kelas tersebut.
- classrooms_clean.csv: seluruh ruangan kandidat.
- timeslots_clean.csv: seluruh timeslot valid kandidat.
- courses_clean.csv: mata kuliah yang muncul pada 25 kelas.
- students_clean.csv: hanya mahasiswa yang terlibat pada 25 kelas.
- enrollments_clean.csv: relasi mahasiswa-mata kuliah yang diturunkan dari anggota 25 kelas.

PENTING:
1. Data ini adalah subset dari dataset simulasi tanpa dosen.
2. Jangan mengubah MAX_SECTIONS=25 jika menggunakan dataset ini.
3. Program utama membaca sections.csv, section_students.csv, classrooms_clean.csv, dan timeslots_clean.csv. File lain disertakan untuk dokumentasi dan pemeriksaan data.
4. Tidak ada data dosen dan tidak ada constraint bentrok dosen.
5. Dataset subset ini konsisten dengan 25 baris pertama sections.csv dari dataset penuh.
