"""
Penjadwalan Ruang Kuliah - Simulated Annealing
Dataset: dataset_penjadwalan_25_kelas
Constraint:
1. Kapasitas ruangan >= jumlah mahasiswa kelas (dijamin melalui domain ruangan valid).
2. Mahasiswa yang sama tidak boleh berada pada dua kelas dengan interval waktu bertumpang tindih.
3. Ruangan tidak boleh digunakan dua kelas dengan interval waktu bertumpang tindih.
4. Setiap kelas paralel harus memperoleh tepat satu jadwal.

Catatan:
- Tidak menggunakan data dosen.
- Data merupakan simulasi.
- Algoritma menggunakan batas waktu dan jadwal pendinginan (cooling schedule)
  agar pencarian tidak berjalan tanpa batas.
"""

from pathlib import Path
from collections import defaultdict
import pandas as pd
import math
import time
import random

# ======================== PENGATURAN ========================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "dataset_penjadwalan_25PAP"
if not DATA_DIR.exists():
    DATA_DIR = BASE_DIR
OUTPUT_FILE = Path(__file__).parent / "hasil_simulated_annealing_25_kelas.csv"
SUMMARY_FILE = Path(__file__).parent / "ringkasan_pengujian_simulated_annealing.csv"
REJECTED_FILE = Path(__file__).parent / "detail_kandidat_ditolak_simulated_annealing.csv"

RANDOM_SEED = 42
TIME_LIMIT_SECONDS = 30

# Parameter Simulated Annealing
INITIAL_TEMPERATURE = 500.0
MIN_TEMPERATURE = 0.01
COOLING_RATE = 0.995
ITERATIONS_PER_TEMP = 50

# Bobot penalti untuk fungsi objektif (cost)
PENALTY_ROOM_CLASH = 100
PENALTY_STUDENT_CLASH = 10


# ======================== MEMBACA DATA ========================

def to_minutes(value):
    """Mengubah HH:MM menjadi menit sejak 00:00."""
    try:
        hour, minute = map(int, str(value).split(":"))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour * 60 + minute
    except (ValueError, TypeError):
        return None


def load_data():
    required_files = [
        "sections.csv",
        "section_students.csv",
        "classrooms_clean.csv",
        "timeslots_clean.csv",
    ]

    missing = [name for name in required_files if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "File dataset tidak ditemukan: "
            + ", ".join(missing)
            + f"\nPastikan folder berada di: {DATA_DIR}"
        )

    sections = pd.read_csv(DATA_DIR / "sections.csv")
    section_students = pd.read_csv(DATA_DIR / "section_students.csv")
    rooms = pd.read_csv(DATA_DIR / "classrooms_clean.csv")
    timeslots = pd.read_csv(DATA_DIR / "timeslots_clean.csv")

    # Validasi kolom yang diperlukan
    required_columns = {
        "sections": {"section_id", "course_id", "student_count"},
        "section_students": {"section_id", "student_id"},
        "rooms": {"classroom_id", "capacity", "building_name", "room_number"},
        "timeslots": {"timeslot_id", "day", "start_time", "end_time"},
    }
    dataframes = {
        "sections": sections,
        "section_students": section_students,
        "rooms": rooms,
        "timeslots": timeslots,
    }
    for name, columns in required_columns.items():
        absent = columns - set(dataframes[name].columns)
        if absent:
            raise ValueError(f"Kolom {sorted(absent)} tidak ditemukan pada {name}.csv")

    # Normalisasi tipe data
    sections["student_count"] = pd.to_numeric(sections["student_count"], errors="raise")
    rooms["capacity"] = pd.to_numeric(rooms["capacity"], errors="raise")

    # Buang baris keanggotaan yang tidak mengacu pada section yang ada
    valid_section_ids = set(sections["section_id"])
    section_students = section_students[
        section_students["section_id"].isin(valid_section_ids)
    ].drop_duplicates(["section_id", "student_id"])

    # Validasi bahwa jumlah anggota sesuai dengan student_count
    actual_counts = section_students.groupby("section_id")["student_id"].nunique()
    for row in sections.itertuples(index=False):
        actual = int(actual_counts.get(row.section_id, 0))
        expected = int(row.student_count)
        if actual != expected:
            raise ValueError(
                f"Jumlah mahasiswa section {row.section_id} tidak cocok: "
                f"sections.csv={expected}, section_students.csv={actual}"
            )

    # Ubah waktu menjadi menit sejak tengah malam dan pastikan interval valid
    timeslots["start_min"] = timeslots["start_time"].apply(to_minutes)
    timeslots["end_min"] = timeslots["end_time"].apply(to_minutes)
    timeslots = timeslots[
        timeslots["start_min"].notna()
        & timeslots["end_min"].notna()
        & (timeslots["end_min"] > timeslots["start_min"])
    ].copy()

    if sections.empty or rooms.empty or timeslots.empty:
        raise ValueError("Data section, ruangan, atau timeslot kosong.")

    return sections, section_students, rooms, timeslots


# ======================== MEMBANGUN DOMAIN & MATRIKS KONFLIK ========================

def intervals_overlap(slot_a, slot_b):
    """True jika dua interval pada hari yang sama saling bertumpang tindih."""
    if slot_a["day"] != slot_b["day"]:
        return False
    return (
        slot_a["start_min"] < slot_b["end_min"]
        and slot_b["start_min"] < slot_a["end_min"]
    )


def build_problem(sections, section_students, rooms, timeslots, rejected_rows):
    students_by_section = defaultdict(set)
    for row in section_students.itertuples(index=False):
        students_by_section[row.section_id].add(row.student_id)

    section_ids = sections["section_id"].tolist()

    # Hitung jumlah mahasiswa yang beririsan antar pasangan section
    conflict_students = {sid: {} for sid in section_ids}
    for i, sec_a in enumerate(section_ids):
        for sec_b in section_ids[i + 1:]:
            shared = len(students_by_section[sec_a] & students_by_section[sec_b])
            if shared > 0:
                conflict_students[sec_a][sec_b] = shared
                conflict_students[sec_b][sec_a] = shared

    room_records = rooms.to_dict("records")
    slot_records = timeslots.to_dict("records")

    # Precompute matriks tumpang tindih antar timeslot agar evaluasi SA sangat cepat
    num_slots = len(slot_records)
    overlap_matrix = [[False] * num_slots for _ in range(num_slots)]
    for i in range(num_slots):
        for j in range(num_slots):
            if intervals_overlap(slot_records[i], slot_records[j]):
                overlap_matrix[i][j] = True

    # Saring kandidat ruangan yang kapasitasnya mencukupi untuk tiap section
    valid_rooms = {}
    capacity_rejected = 0
    for row in sections.itertuples(index=False):
        eligible = [
            room_idx
            for room_idx, room in enumerate(room_records)
            if int(room["capacity"]) >= int(row.student_count)
        ]
        if not eligible:
            raise ValueError(
                f"Tidak ada ruangan dengan kapasitas >= {row.student_count} "
                f"untuk {row.section_id}."
            )
        for room_idx, room in enumerate(room_records):
            if int(room["capacity"]) >= int(row.student_count):
                continue
            for slot in slot_records:
                capacity_rejected += 1
                rejected_rows.append({
                    "rejection_type": "Penyaringan domain",
                    "section_id": row.section_id,
                    "course_id": row.course_id,
                    "student_count": int(row.student_count),
                    "candidate_classroom_id": room["classroom_id"],
                    "candidate_building": room["building_name"],
                    "candidate_room": room["room_number"],
                    "room_capacity": int(room["capacity"]),
                    "candidate_timeslot_id": slot["timeslot_id"],
                    "day": slot["day"], "start_time": slot["start_time"],
                    "end_time": slot["end_time"],
                    "reason_rejected": "Kapasitas ruangan tidak mencukupi",
                    "conflicting_section_id": "", "conflict_types": "",
                    "current_cost": "", "proposed_cost": "", "delta_cost": "",
                    "temperature": "", "acceptance_probability": "",
                    "random_draw": "",
                })
        valid_rooms[row.section_id] = eligible

    return (
        section_ids,
        valid_rooms,
        conflict_students,
        overlap_matrix,
        room_records,
        slot_records,
        capacity_rejected,
    )


# ======================== FUNGSI OBJEKTIF (COST) ========================

def calculate_cost(assignment, section_ids, conflict_students, overlap_matrix):
    """
    Menghitung total penalti (energi) dari sebuah solusi lengkap.
    Cost = 0 berarti jadwal sepenuhnya valid tanpa konflik ruangan maupun mahasiswa.
    """
    room_clashes = 0
    student_clashes = 0

    for i, sec_a in enumerate(section_ids):
        room_a, slot_a = assignment[sec_a]
        for sec_b in section_ids[i + 1:]:
            room_b, slot_b = assignment[sec_b]

            if overlap_matrix[slot_a][slot_b]:
                if room_a == room_b:
                    room_clashes += 1
                if sec_b in conflict_students[sec_a]:
                    student_clashes += conflict_students[sec_a][sec_b]

    total_cost = (
        room_clashes * PENALTY_ROOM_CLASH
        + student_clashes * PENALTY_STUDENT_CLASH
    )
    return total_cost


# ======================== ALGORITMA SIMULATED ANNEALING ========================

def simulated_annealing(
    section_ids,
    valid_rooms,
    conflict_students,
    overlap_matrix,
    num_slots,
    time_limit,
    section_lookup,
    room_records,
    slot_records,
    rejected_rows,
):
    start_time = time.perf_counter()
    deadline = start_time + time_limit
    rng = random.Random(RANDOM_SEED)

    # 1. Inisialisasi solusi awal secara acak (kapasitas ruangan sudah pasti terpenuhi)
    current_assignment = {
        sid: (rng.choice(valid_rooms[sid]), rng.randrange(num_slots))
        for sid in section_ids
    }
    current_cost = calculate_cost(
        current_assignment, section_ids, conflict_students, overlap_matrix
    )

    best_assignment = current_assignment.copy()
    best_cost = current_cost

    temperature = INITIAL_TEMPERATURE
    iterations = 0
    proposals_checked = 0
    metropolis_rejected = 0
    timed_out = False

    # 2. Loop pendinginan (cooling loop)
    while temperature > MIN_TEMPERATURE and best_cost > 0:
        if time.perf_counter() >= deadline:
            timed_out = True
            break

        for _ in range(ITERATIONS_PER_TEMP):
            if time.perf_counter() >= deadline:
                timed_out = True
                break

            iterations += 1

            # Bangkitkan solusi tetangga (neighbor): ubah ruangan & slot 1 kelas acak
            target_section = rng.choice(section_ids)
            old_candidate = current_assignment[target_section]
            new_candidate = (
                rng.choice(valid_rooms[target_section]),
                rng.randrange(num_slots),
            )

            # Hindari evaluasi ulang jika kandidat kebetulan identik
            if new_candidate == old_candidate:
                continue

            proposals_checked += 1
            current_assignment[target_section] = new_candidate
            new_cost = calculate_cost(
                current_assignment, section_ids, conflict_students, overlap_matrix
            )
            delta = new_cost - current_cost

            # Kriteria Metropolis: terima jika lebih baik, atau dengan probabilitas exp(-delta / T)
            acceptance_probability = 1.0 if delta <= 0 else math.exp(-delta / temperature)
            random_draw = None if delta <= 0 else rng.random()
            accepted = delta <= 0 or random_draw < acceptance_probability
            if accepted:
                current_cost = new_cost
                if current_cost < best_cost:
                    best_cost = current_cost
                    best_assignment = current_assignment.copy()
                    if best_cost == 0:
                        break
            else:
                # Tolak perubahan dan kembalikan ke state sebelumnya
                metropolis_rejected += 1
                new_room_idx, new_slot_idx = new_candidate
                new_room, new_slot = room_records[new_room_idx], slot_records[new_slot_idx]
                conflict_sections = []
                conflict_types = set()
                for other_section, (other_room_idx, other_slot_idx) in current_assignment.items():
                    if other_section == target_section:
                        continue
                    if not overlap_matrix[new_slot_idx][other_slot_idx]:
                        continue
                    if new_room_idx == other_room_idx:
                        conflict_types.add("Bentrok ruangan")
                        conflict_sections.append(str(other_section))
                    if other_section in conflict_students[target_section]:
                        conflict_types.add("Bentrok mahasiswa")
                        conflict_sections.append(str(other_section))
                rejected_rows.append({
                    "rejection_type": "Proposal Simulated Annealing",
                    "section_id": target_section,
                    "course_id": section_lookup[target_section]["course_id"],
                    "student_count": int(section_lookup[target_section]["student_count"]),
                    "candidate_classroom_id": new_room["classroom_id"],
                    "candidate_building": new_room["building_name"],
                    "candidate_room": new_room["room_number"],
                    "room_capacity": int(new_room["capacity"]),
                    "candidate_timeslot_id": new_slot["timeslot_id"],
                    "day": new_slot["day"], "start_time": new_slot["start_time"],
                    "end_time": new_slot["end_time"],
                    "reason_rejected": "Ditolak oleh kriteria Metropolis (kenaikan cost tidak diterima)",
                    "conflicting_section_id": ";".join(conflict_sections),
                    "conflict_types": "; ".join(sorted(conflict_types)) or "Tidak ada konflik constraint pada kelas yang dipindah",
                    "current_cost": current_cost, "proposed_cost": new_cost,
                    "delta_cost": delta, "temperature": temperature,
                    "acceptance_probability": acceptance_probability,
                    "random_draw": random_draw,
                })
                current_assignment[target_section] = old_candidate

        temperature *= COOLING_RATE

    elapsed = time.perf_counter() - start_time
    success = best_cost == 0

    return (
        best_assignment,
        best_cost,
        success,
        timed_out,
        iterations,
        temperature,
        elapsed,
        proposals_checked,
        metropolis_rejected,
    )


# ======================== VALIDASI HASIL ========================

def validate_solution(
    assignment,
    section_ids,
    conflict_students,
    room_records,
    slot_records,
    sections,
):
    violations = []

    if len(assignment) != len(section_ids):
        violations.append(
            f"Ada {len(section_ids) - len(assignment)} section yang belum terjadwal."
        )

    section_lookup = sections.set_index("section_id").to_dict("index")

    assigned_ids = list(assignment.keys())
    for i, section_a in enumerate(assigned_ids):
        room_a_idx, slot_a_idx = assignment[section_a]
        room_a = room_records[room_a_idx]
        slot_a = slot_records[slot_a_idx]
        if int(room_a["capacity"]) < int(section_lookup[section_a]["student_count"]):
            violations.append(f"Kapasitas ruangan kurang: {section_a}")

        for section_b in assigned_ids[i + 1:]:
            room_b_idx, slot_b_idx = assignment[section_b]
            room_b = room_records[room_b_idx]
            slot_b = slot_records[slot_b_idx]

            if intervals_overlap(slot_a, slot_b):
                if room_a["classroom_id"] == room_b["classroom_id"]:
                    violations.append(
                        f"Bentrok ruangan: {section_a} dan {section_b}"
                    )
                if section_b in conflict_students[section_a]:
                    violations.append(
                        f"Bentrok mahasiswa: {section_a} dan {section_b}"
                    )

    return violations


# ======================== MENYIMPAN HASIL ========================

def save_schedule(
    assignment,
    sections,
    room_records,
    slot_records,
):
    section_lookup = sections.set_index("section_id").to_dict("index")
    output_rows = []

    for section_id, (room_index, slot_index) in assignment.items():
        section = section_lookup[section_id]
        room = room_records[room_index]
        slot = slot_records[slot_index]

        output_rows.append({
            "section_id": section_id,
            "course_id": section["course_id"],
            "student_count": int(section["student_count"]),
            "classroom_id": room["classroom_id"],
            "building_name": room["building_name"],
            "room_number": room["room_number"],
            "room_capacity": int(room["capacity"]),
            "timeslot_id": slot["timeslot_id"],
            "day": slot["day"],
            "start_time": slot["start_time"],
            "end_time": slot["end_time"],
        })

    result = pd.DataFrame(output_rows)
    if not result.empty:
        result = result.sort_values(
            ["day", "start_time", "classroom_id"]
        ).reset_index(drop=True)
    result.to_csv(OUTPUT_FILE, index=False)
    return result


# ======================== PROGRAM UTAMA ========================

def write_reports(sections, section_students, rooms, timeslots, assignment,
                  best_cost, success, timed_out, iterations, final_temp, elapsed,
                  proposals_checked, metropolis_rejected, capacity_rejected,
                  violations, rejected_rows):
    room_rejected = sum("Bentrok ruangan" in str(row.get("conflict_types", ""))
                        for row in rejected_rows
                        if row.get("rejection_type") == "Proposal Simulated Annealing")
    student_rejected = sum("Bentrok mahasiswa" in str(row.get("conflict_types", ""))
                           for row in rejected_rows
                           if row.get("rejection_type") == "Proposal Simulated Annealing")
    summary = {
        "status": "BERHASIL" if success and not violations else "BELUM NOL KONFLIK",
        "kelas_total": len(sections), "kelas_terjadwal": len(assignment),
        "mahasiswa_unik": section_students["student_id"].nunique(),
        "jumlah_ruangan": len(rooms), "jumlah_timeslot_valid": len(timeslots),
        "iterasi": iterations, "kandidat_perubahan_diperiksa": proposals_checked,
        "perubahan_ditolak_metropolis": metropolis_rejected,
        "penolakan_metropolis_dengan_bentrok_ruangan": room_rejected,
        "penolakan_metropolis_dengan_bentrok_mahasiswa": student_rejected,
        "kombinasi_ditolak_kapasitas": capacity_rejected,
        "cost_terbaik": best_cost, "suhu_akhir": round(final_temp, 6),
        "jumlah_pelanggaran_validasi": len(violations),
        "batas_waktu_tercapai": timed_out,
        "waktu_pencarian_detik": round(elapsed, 6),
    }
    pd.DataFrame([summary]).to_csv(SUMMARY_FILE, index=False)
    columns = ["rejection_type", "section_id", "course_id", "student_count",
               "candidate_classroom_id", "candidate_building", "candidate_room",
               "room_capacity", "candidate_timeslot_id", "day", "start_time", "end_time",
               "reason_rejected", "conflicting_section_id", "conflict_types",
               "current_cost", "proposed_cost", "delta_cost", "temperature",
               "acceptance_probability", "random_draw"]
    pd.DataFrame(rejected_rows, columns=columns).to_csv(REJECTED_FILE, index=False)
    return summary


def main():
    print("=" * 68)
    print("PENJADWALAN RUANG KULIAH - ALGORITMA SIMULATED ANNEALING")
    print("=" * 68)
    try:
        sections, section_students, rooms, timeslots = load_data()
        rejected_rows = []
        (section_ids, valid_rooms, conflict_students, overlap_matrix,
         room_records, slot_records, capacity_rejected) = build_problem(
             sections, section_students, rooms, timeslots, rejected_rows)
        section_lookup = sections.set_index("section_id").to_dict("index")
        (assignment, best_cost, success, timed_out, iterations, final_temp,
         elapsed, proposals_checked, metropolis_rejected) = simulated_annealing(
            section_ids, valid_rooms, conflict_students, overlap_matrix,
            len(slot_records), TIME_LIMIT_SECONDS, section_lookup,
            room_records, slot_records, rejected_rows)
        violations = validate_solution(assignment, section_ids, conflict_students,
                                       room_records, slot_records, sections)
        summary = write_reports(sections, section_students, rooms, timeslots,
                                assignment, best_cost, success, timed_out,
                                iterations, final_temp, elapsed, proposals_checked,
                                metropolis_rejected, capacity_rejected,
                                violations, rejected_rows)

        room_rejected = summary["penolakan_metropolis_dengan_bentrok_ruangan"]
        student_rejected = summary["penolakan_metropolis_dengan_bentrok_mahasiswa"]
        print("\n[1] RINGKASAN PERMASALAHAN")
        print(f"Program menyusun jadwal untuk {len(section_ids)} kelas paralel dengan Simulated Annealing.")
        print("\n[2] DATA PENJADWALAN")
        print(f"Jumlah kelas          : {len(section_ids)}")
        print(f"Jumlah ruangan        : {len(room_records)}")
        print(f"Jumlah timeslot valid : {len(slot_records)}")
        print(f"Jumlah mahasiswa unik : {section_students['student_id'].nunique()}")
        print("\n[3] BATASAN YANG DIPERIKSA")
        print("1. Kapasitas ruangan harus mencukupi.")
        print("2. Ruangan tidak boleh dipakai bersamaan.")
        print("3. Mahasiswa tidak boleh bentrok jadwal.")
        print("4. Semua kelas harus dijadwalkan.")
        print("\n[4] PROSES PENCARIAN SIMULATED ANNEALING")
        print(f"Iterasi                         : {iterations}")
        print(f"Kandidat perubahan diperiksa    : {proposals_checked}")
        print(f"Perubahan ditolak Metropolis    : {metropolis_rejected}")
        print(f"Penolakan dengan bentrok ruang  : {room_rejected}")
        print(f"Penolakan dengan bentrok mhs    : {student_rejected}")
        print(f"Disaring karena kapasitas       : {capacity_rejected}")
        print(f"Cost terbaik                    : {best_cost}")
        print(f"Suhu akhir                      : {final_temp:.6f}")
        print(f"Waktu pencarian                 : {elapsed:.6f} detik")
        if timed_out:
            print("Catatan: batas waktu pencarian tercapai.")

        print("\n[5] CONTOH KANDIDAT YANG DITOLAK")
        example = next((row for row in rejected_rows
                        if row.get("rejection_type") == "Proposal Simulated Annealing"
                        and row.get("conflict_types") not in
                        ("", "Tidak ada konflik constraint pada kelas yang dipindah")), None)
        if example:
            print(f"Contoh 1: {example['reason_rejected']}")
            print(f"  Konflik terdeteksi : {example['conflict_types']}")
            print(f"  Kelas yang dicoba  : {example['section_id']}")
            print(f"  Berkonflik dengan  : {example['conflicting_section_id']}")
            print(f"  Hari               : {example['day']}")
            print(f"  Ruangan            : {example['candidate_room']} ({example['candidate_building']})")
            print(f"  Waktu kandidat     : {example['start_time']} - {example['end_time']}")
            print(f"  Cost lama / usulan : {example['current_cost']} / {example['proposed_cost']}")
        else:
            example = next((row for row in rejected_rows
                            if row.get("rejection_type") == "Proposal Simulated Annealing"), None)
            if example:
                print("Contoh proposal ditolak kriteria Metropolis (tidak ada konflik constraint langsung pada kelas yang dipindah).")
                print(f"  Kelas yang dicoba  : {example['section_id']}")
                print(f"  Hari dan waktu     : {example['day']} {example['start_time']} - {example['end_time']}")
                print(f"  Cost lama / usulan : {example['current_cost']} / {example['proposed_cost']}")
            else:
                print("Tidak ada proposal yang ditolak pada eksekusi ini.")

        print("\n[6] HASIL PENYELESAIAN")
        print(f"Kelas berhasil dijadwalkan : {len(assignment)} dari {len(section_ids)}")
        print(f"Jumlah pelanggaran         : {len(violations)}")
        if success and not violations:
            print("\nSTATUS: BERHASIL")
            print("Permasalahan penjadwalan berhasil diselesaikan.")
        elif violations:
            print("\nSTATUS: SOLUSI TERBAIK, MASIH ADA PELANGGARAN")
            for item in violations[:20]:
                print("-", item)
        else:
            print("\nSTATUS: SOLUSI BELUM LENGKAP")

        result = save_schedule(assignment, sections, room_records, slot_records)
        print(f"\nJadwal tersimpan: {OUTPUT_FILE}")
        if not result.empty:
            print("\nContoh hasil jadwal:")
            print(result.head(10).to_string(index=False))
        print("\nCSV yang dibuat:")
        print(f"- {OUTPUT_FILE.name}\n- {SUMMARY_FILE.name}\n- {REJECTED_FILE.name}")
    except Exception as error:
        print("\nTERJADI KESALAHAN:")
        print(error)
        raise


if __name__ == "__main__":
    main()
