"""Penjadwalan ruang kuliah dengan Backtracking dan laporan CSV terperinci.

Dataset yang diharapkan (struktur asli):
  dataset_penjadwalan_25PAP/sections.csv
  dataset_penjadwalan_25PAP/section_students.csv
  dataset_penjadwalan_25PAP/classrooms_clean.csv
  dataset_penjadwalan_25PAP/timeslots_clean.csv

Dependensi: pandas (python -m pip install pandas)
"""

from collections import defaultdict
from pathlib import Path
import random
import time

import pandas as pd

# ======================== PENGATURAN ASLI ========================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset_penjadwalan_25PAP"
OUTPUT_FILE = BASE_DIR / "hasil_backtracking_25_kelas.csv"
SUMMARY_FILE = BASE_DIR / "ringkasan_pengujian_backtracking.csv"
REJECTED_FILE = BASE_DIR / "detail_kandidat_ditolak_backtracking.csv"
RANDOM_SEED = 42
TIME_LIMIT_SECONDS = 30


def to_minutes(value):
    """Mengubah HH:MM menjadi menit sejak tengah malam."""
    try:
        hour, minute = map(int, str(value).split(":"))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour * 60 + minute
    except (ValueError, TypeError):
        return None


def load_data():
    required_files = ["sections.csv", "section_students.csv",
                      "classrooms_clean.csv", "timeslots_clean.csv"]
    missing = [name for name in required_files if not (DATA_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "File dataset tidak ditemukan: " + ", ".join(missing)
            + f"\nFolder dataset yang diharapkan: {DATA_DIR}"
        )

    sections = pd.read_csv(DATA_DIR / "sections.csv")
    section_students = pd.read_csv(DATA_DIR / "section_students.csv")
    rooms = pd.read_csv(DATA_DIR / "classrooms_clean.csv")
    timeslots = pd.read_csv(DATA_DIR / "timeslots_clean.csv")
    required_columns = {
        "sections": {"section_id", "course_id", "student_count"},
        "section_students": {"section_id", "student_id"},
        "rooms": {"classroom_id", "capacity", "building_name", "room_number"},
        "timeslots": {"timeslot_id", "day", "start_time", "end_time"},
    }
    for name, frame in {"sections": sections, "section_students": section_students,
                        "rooms": rooms, "timeslots": timeslots}.items():
        absent = required_columns[name] - set(frame.columns)
        if absent:
            raise ValueError(f"Kolom {sorted(absent)} tidak ditemukan pada {name}.csv")

    sections["student_count"] = pd.to_numeric(sections["student_count"], errors="raise")
    rooms["capacity"] = pd.to_numeric(rooms["capacity"], errors="raise")
    section_students = section_students[
        section_students["section_id"].isin(set(sections["section_id"]))
    ].drop_duplicates(["section_id", "student_id"])
    actual_counts = section_students.groupby("section_id")["student_id"].nunique()
    for row in sections.itertuples(index=False):
        actual = int(actual_counts.get(row.section_id, 0))
        if actual != int(row.student_count):
            raise ValueError(
                f"Jumlah mahasiswa section {row.section_id} tidak cocok: "
                f"sections.csv={int(row.student_count)}, section_students.csv={actual}"
            )
    timeslots = timeslots.copy()
    timeslots["start_min"] = timeslots["start_time"].apply(to_minutes)
    timeslots["end_min"] = timeslots["end_time"].apply(to_minutes)
    timeslots = timeslots[
        timeslots["start_min"].notna() & timeslots["end_min"].notna()
        & (timeslots["end_min"] > timeslots["start_min"])
    ].copy()
    if sections.empty or rooms.empty or timeslots.empty:
        raise ValueError("Data section, ruangan, atau timeslot kosong.")
    return sections, section_students, rooms, timeslots


def intervals_overlap(slot_a, slot_b):
    return (slot_a["day"] == slot_b["day"]
            and slot_a["start_min"] < slot_b["end_min"]
            and slot_b["start_min"] < slot_a["end_min"])


def build_problem(sections, section_students, rooms, timeslots, rejected_rows):
    students_by_section = defaultdict(set)
    for row in section_students.itertuples(index=False):
        students_by_section[row.section_id].add(row.student_id)
    section_ids = sections["section_id"].tolist()
    conflict_students = {sid: set() for sid in section_ids}
    student_to_sections = defaultdict(list)
    for sid, students in students_by_section.items():
        for student in students:
            student_to_sections[student].append(sid)
    for related in student_to_sections.values():
        for a in related:
            conflict_students[a].update(b for b in related if b != a)

    room_records = rooms.to_dict("records")
    slot_records = timeslots.to_dict("records")
    domains = {}
    section_info = {}
    capacity_rejected = 0
    for row in sections.itertuples(index=False):
        possible = []
        for ri, room in enumerate(room_records):
            if int(room["capacity"]) < int(row.student_count):
                for si, slot in enumerate(slot_records):
                    capacity_rejected += 1
                    rejected_rows.append(rejection_row(
                        row.section_id, row.course_id, row.student_count,
                        room, slot, "Kapasitas ruangan tidak mencukupi", "", None
                    ))
                continue
            possible.extend((ri, si) for si in range(len(slot_records)))
        domains[row.section_id] = possible
        if not possible:
            raise ValueError(
                f"Tidak ada kombinasi ruangan-waktu yang memenuhi kapasitas untuk {row.section_id}."
            )
        section_info[row.section_id] = {
            "course_id": row.course_id,
            "student_count": int(row.student_count),
            "students": students_by_section[row.section_id],
        }
    return (section_ids, domains, conflict_students, section_info,
            room_records, slot_records, capacity_rejected)


def rejection_row(section_id, course_id, student_count, room, slot,
                  reason, competing_section, competing_slot):
    return {
        "section_id": section_id, "course_id": course_id,
        "student_count": int(student_count), "candidate_classroom_id": room["classroom_id"],
        "candidate_building": room["building_name"], "candidate_room": room["room_number"],
        "room_capacity": int(room["capacity"]), "candidate_timeslot_id": slot["timeslot_id"],
        "day": slot["day"], "start_time": slot["start_time"], "end_time": slot["end_time"],
        "reason_rejected": reason, "conflicting_section_id": competing_section,
        "conflicting_timeslot_id": competing_slot["timeslot_id"] if competing_slot else "",
        "conflicting_start_time": competing_slot["start_time"] if competing_slot else "",
        "conflicting_end_time": competing_slot["end_time"] if competing_slot else "",
    }


def is_candidate_valid(section_id, candidate, assignment, conflict_students,
                       section_info, room_records, slot_records, stats, rejected_rows):
    """Periksa kandidat dan rekam penolakan yang benar-benar terjadi saat MRV."""
    ri, si = candidate
    room, slot = room_records[ri], slot_records[si]
    stats["candidate_checked"] += 1
    for other_section, other_candidate in assignment.items():
        ori, osi = other_candidate
        other_room, other_slot = room_records[ori], slot_records[osi]
        if not intervals_overlap(slot, other_slot):
            continue
        reason = None
        if room["classroom_id"] == other_room["classroom_id"]:
            reason = "Bentrok ruangan"
            stats["room_rejected"] += 1
        elif other_section in conflict_students[section_id]:
            reason = "Bentrok mahasiswa"
            stats["student_rejected"] += 1
        if reason:
            rejected_rows.append(rejection_row(
                section_id, section_info[section_id]["course_id"],
                section_info[section_id]["student_count"], room, slot,
                reason, other_section, other_slot
            ))
            return False
    return True


def backtracking(section_ids, domains, conflict_students, section_info,
                 room_records, slot_records, time_limit, rejected_rows):
    start_time = time.perf_counter()
    deadline = start_time + time_limit
    assignment, nodes_visited, timed_out = {}, 0, False
    stats = {"candidate_checked": 0, "room_rejected": 0, "student_rejected": 0}
    rng = random.Random(RANDOM_SEED)
    shuffled_domains = {}
    for sid, candidates in domains.items():
        shuffled = candidates.copy()
        rng.shuffle(shuffled)
        shuffled_domains[sid] = shuffled

    def choose_unassigned_section():
        best_section, best_candidates = None, None
        for sid in section_ids:
            if sid in assignment:
                continue
            valid = [c for c in shuffled_domains[sid]
                     if is_candidate_valid(sid, c, assignment, conflict_students,
                                           section_info, room_records, slot_records,
                                           stats, rejected_rows)]
            if best_candidates is None or len(valid) < len(best_candidates):
                best_section, best_candidates = sid, valid
            if not best_candidates:
                break
        return best_section, best_candidates

    def search():
        nonlocal nodes_visited, timed_out
        if time.perf_counter() >= deadline:
            timed_out = True
            return False
        if len(assignment) == len(section_ids):
            return True
        sid, candidates = choose_unassigned_section()
        if not candidates:
            return False
        for candidate in candidates:
            if time.perf_counter() >= deadline:
                timed_out = True
                return False
            nodes_visited += 1
            assignment[sid] = candidate
            if search():
                return True
            del assignment[sid]
            if timed_out:
                return False
        return False

    success = search()
    return assignment.copy(), success, timed_out, nodes_visited, time.perf_counter() - start_time, stats


def validate_solution(assignment, section_ids, section_info, conflict_students,
                      room_records, slot_records):
    violations = []
    if len(assignment) != len(section_ids):
        violations.append(f"Ada {len(section_ids) - len(assignment)} kelas belum terjadwal.")
    assigned = list(assignment)
    for i, a in enumerate(assigned):
        rai, sai = assignment[a]
        room_a, slot_a = room_records[rai], slot_records[sai]
        if room_a["capacity"] < section_info[a]["student_count"]:
            violations.append(f"Kapasitas kurang: {a}")
        for b in assigned[i + 1:]:
            rbi, sbi = assignment[b]
            room_b, slot_b = room_records[rbi], slot_records[sbi]
            if intervals_overlap(slot_a, slot_b):
                if room_a["classroom_id"] == room_b["classroom_id"]:
                    violations.append(f"Bentrok ruangan: {a} dan {b}")
                if b in conflict_students[a]:
                    violations.append(f"Bentrok mahasiswa: {a} dan {b}")
    return violations


def save_schedule(assignment, sections, section_info, room_records, slot_records):
    section_lookup = sections.set_index("section_id").to_dict("index")
    rows = []
    for sid, (ri, si) in assignment.items():
        sec, room, slot = section_lookup[sid], room_records[ri], slot_records[si]
        rows.append({
            "section_id": sid, "course_id": sec["course_id"],
            "student_count": int(sec["student_count"]), "classroom_id": room["classroom_id"],
            "building_name": room["building_name"], "room_number": room["room_number"],
            "room_capacity": int(room["capacity"]), "timeslot_id": slot["timeslot_id"],
            "day": slot["day"], "start_time": slot["start_time"], "end_time": slot["end_time"],
        })
    result = pd.DataFrame(rows, columns=[
        "section_id", "course_id", "student_count", "classroom_id", "building_name",
        "room_number", "room_capacity", "timeslot_id", "day", "start_time", "end_time",
    ])
    if not result.empty:
        result = result.sort_values(["day", "start_time", "classroom_id"]).reset_index(drop=True)
    result.to_csv(OUTPUT_FILE, index=False)
    return result


def write_reports(sections, section_students, rooms, timeslots, assignment,
                  success, timed_out, nodes, elapsed, stats, capacity_rejected,
                  violations, rejected_rows):
    summary = {
        "status": "BERHASIL" if success and not violations else "BELUM LENGKAP/ADA PELANGGARAN",
        "kelas_total": len(sections), "kelas_terjadwal": len(assignment),
        "mahasiswa_unik": section_students["student_id"].nunique(),
        "jumlah_ruangan": len(rooms), "jumlah_timeslot_valid": len(timeslots),
        "node_pencarian": nodes, "kandidat_diperiksa": stats["candidate_checked"],
        "ditolak_bentrok_ruangan": stats["room_rejected"],
        "ditolak_bentrok_mahasiswa": stats["student_rejected"],
        "kombinasi_ditolak_kapasitas": capacity_rejected,
        "jumlah_pelanggaran_validasi": len(violations), "batas_waktu_tercapai": timed_out,
        "waktu_pencarian_detik": round(elapsed, 6),
    }
    pd.DataFrame([summary]).to_csv(SUMMARY_FILE, index=False)
    columns = ["section_id", "course_id", "student_count", "candidate_classroom_id",
               "candidate_building", "candidate_room", "room_capacity", "candidate_timeslot_id",
               "day", "start_time", "end_time", "reason_rejected", "conflicting_section_id",
               "conflicting_timeslot_id", "conflicting_start_time", "conflicting_end_time"]
    pd.DataFrame(rejected_rows, columns=columns).to_csv(REJECTED_FILE, index=False)
    return summary


def main():
    print("=" * 68)
    print("PENJADWALAN RUANG KULIAH - ALGORITMA BACKTRACKING")
    print("=" * 68)
    try:
        sections, section_students, rooms, timeslots = load_data()
        rejected_rows = []
        problem = build_problem(sections, section_students, rooms, timeslots, rejected_rows)
        (section_ids, domains, conflict_students, section_info,
         room_records, slot_records, capacity_rejected) = problem
        assignment, success, timed_out, nodes, elapsed, stats = backtracking(
            section_ids, domains, conflict_students, section_info,
            room_records, slot_records, TIME_LIMIT_SECONDS, rejected_rows
        )
        violations = validate_solution(assignment, section_ids, section_info,
                                       conflict_students, room_records, slot_records)
        print("\n[1] RINGKASAN PERMASALAHAN")
        print(f"Program bertugas menyusun jadwal untuk {len(section_ids)} kelas paralel tanpa bentrok.")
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
        print("\n[4] PROSES PENCARIAN BACKTRACKING")
        print(f"Node pencarian              : {nodes}")
        print(f"Kandidat diperiksa          : {stats['candidate_checked']}")
        print(f"Ditolak karena ruang        : {stats['room_rejected']}")
        print(f"Ditolak karena mahasiswa   : {stats['student_rejected']}")
        print(f"Disaring karena kapasitas  : {capacity_rejected}")
        print(f"Waktu pencarian             : {elapsed:.6f} detik")
        if timed_out:
            print("Catatan: batas waktu pencarian tercapai.")

        print("\n[5] CONTOH KANDIDAT YANG DITOLAK")
        example = next((row for row in rejected_rows
                        if row["reason_rejected"] in ("Bentrok ruangan", "Bentrok mahasiswa")), None)
        if example:
            print(f"Contoh 1: {example['reason_rejected']}")
            print(f"  Kelas yang dicoba : {example['section_id']}")
            print(f"  Berkonflik dengan : {example['conflicting_section_id']}")
            print(f"  Hari              : {example['day']}")
            print(f"  Ruangan           : {example['candidate_room']} ({example['candidate_building']})")
            print(f"  Waktu kandidat    : {example['start_time']} - {example['end_time']}")
            print(f"  Waktu kelas lain  : {example['conflicting_start_time']} - {example['conflicting_end_time']}")
        else:
            print("Tidak ada kandidat bentrok yang ditolak selama pencarian.")

        print("\n[6] HASIL PENYELESAIAN")
        print(f"Kelas berhasil dijadwalkan : {len(assignment)} dari {len(section_ids)}")
        print(f"Jumlah pelanggaran         : {len(violations)}")
        if success and not violations:
            print("\nSTATUS: BERHASIL")
            print("Permasalahan penjadwalan berhasil diselesaikan.")
        elif violations:
            print("\nSTATUS: TERDAPAT PELANGGARAN")
            for item in violations[:20]:
                print("-", item)
        else:
            print("\nSTATUS: SOLUSI BELUM LENGKAP")
            if timed_out:
                print("Pencarian berhenti karena batas waktu tercapai.")

        if assignment:
            result = save_schedule(assignment, sections, section_info, room_records, slot_records)
            print(f"\nJadwal tersimpan: {OUTPUT_FILE}")
            print(result.head(10).to_string(index=False))
        else:
            # Tetap buat CSV jadwal berheader ketika tidak ada kelas berhasil ditempatkan.
            save_schedule({}, sections, section_info, room_records, slot_records)
        summary = write_reports(sections, section_students, rooms, timeslots, assignment,
                                success, timed_out, nodes, elapsed, stats,
                                capacity_rejected, violations, rejected_rows)
        print("\nCSV yang dibuat:")
        print(f"- {OUTPUT_FILE.name}\n- {SUMMARY_FILE.name}\n- {REJECTED_FILE.name}")
    except Exception as error:
        print("\nTERJADI KESALAHAN:")
        print(error)
        raise


if __name__ == "__main__":
    main()
