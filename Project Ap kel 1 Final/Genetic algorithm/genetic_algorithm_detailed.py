from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Tuple
import argparse
import csv
import random
import time


@dataclass(frozen=True)
class Section:
    section_id: str
    course_id: str
    course_name: str
    department: str
    section_number: int
    student_count: int
    students: FrozenSet[str]


@dataclass(frozen=True)
class Room:
    classroom_id: str
    building_name: str
    room_number: str
    capacity: int
    room_type: str


@dataclass(frozen=True)
class TimeSlot:
    timeslot_id: str
    day: str
    start_time: str
    end_time: str
    start_min: int
    end_min: int


@dataclass(frozen=True)
class Gene:
    slot_index: int
    room_index: int


# Bobot penalti (sama dengan SA dan Backtracking)
PENALTY_ROOM_CLASH = 100
PENALTY_STUDENT_CLASH = 10
TIME_LIMIT_SECONDS = 30


def _to_minutes(hhmm: str) -> int | None:
    try:
        hh, mm = str(hhmm).strip().split(":")
        hour, minute = int(hh), int(mm)
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour * 60 + minute
    except (ValueError, TypeError):
        return None


def load_dataset(dataset_dir: Path) -> Tuple[List[Section], List[Room], List[TimeSlot]]:
    sections_path = dataset_dir / "sections.csv"
    courses_path = dataset_dir / "courses_clean.csv"
    sec_students_path = dataset_dir / "section_students.csv"
    rooms_path = dataset_dir / "classrooms_clean.csv"
    slots_path = dataset_dir / "timeslots_clean.csv"

    for p in (sections_path, sec_students_path, rooms_path, slots_path):
        if not p.exists():
            raise FileNotFoundError(f"File dataset tidak ditemukan: {p}")

    courses_meta: Dict[str, Tuple[str, str]] = {}
    if courses_path.exists():
        with courses_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                courses_meta[row["course_id"].strip()] = (
                    row["course_name"].strip(),
                    row["department"].strip(),
                )

    students_by_section: Dict[str, set] = {}
    with sec_students_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["section_id"].strip()
            students_by_section.setdefault(sid, set()).add(row["student_id"].strip())

    sections: List[Section] = []
    with sections_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["section_id"].strip()
            cid = row["course_id"].strip()
            expected_count = int(row["student_count"])
            stu_set = frozenset(students_by_section.get(sid, set()))
            if len(stu_set) != expected_count:
                raise ValueError(
                    f"Jumlah mahasiswa section {sid} tidak cocok: "
                    f"sections.csv={expected_count}, section_students.csv={len(stu_set)}"
                )
            cname, dept = courses_meta.get(cid, (f"Course-{cid}", "-"))
            sections.append(
                Section(
                    section_id=sid,
                    course_id=cid,
                    course_name=cname,
                    department=dept,
                    section_number=int(row["section_number"]),
                    student_count=expected_count,
                    students=stu_set,
                )
            )

    rooms: List[Room] = []
    with rooms_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rooms.append(
                Room(
                    classroom_id=row["classroom_id"].strip(),
                    building_name=row["building_name"].strip(),
                    room_number=row["room_number"].strip(),
                    capacity=int(row["capacity"]),
                    room_type=row["room_type"].strip(),
                )
            )

    # Muat SEMUA 56 timeslot valid tanpa pembatasan jam 08.00-17.00
    slots: List[TimeSlot] = []
    with slots_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            st = row["start_time"].strip()
            et = row["end_time"].strip()
            s_min = _to_minutes(st)
            e_min = _to_minutes(et)
            if s_min is not None and e_min is not None and e_min > s_min:
                slots.append(
                    TimeSlot(
                        timeslot_id=row["timeslot_id"].strip(),
                        day=row["day"].strip(),
                        start_time=st,
                        end_time=et,
                        start_min=s_min,
                        end_min=e_min,
                    )
                )

    if not sections or not rooms or not slots:
        raise ValueError("Data section, ruangan, atau timeslot kosong.")

    return sections, rooms, slots


class GeneticScheduler:
    def __init__(
        self,
        sections: List[Section],
        rooms: List[Room],
        slots: List[TimeSlot],
        population_size: int = 80,
        generations: int = 0,
        mutation_rate: float = 0.08,
        crossover_rate: float = 0.90,
        tournament_size: int = 4,
        elite_count: int = 6,
        time_limit: float = TIME_LIMIT_SECONDS,
        seed: int = 42,
    ):
        self.sections = sections
        self.rooms = rooms
        self.slots = slots
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size
        self.elite_count = elite_count
        self.time_limit = time_limit
        self.rng = random.Random(seed)
        self.history: List[Dict[str, float]] = []
        self.candidates_evaluated = 0
        self.room_clash_events = 0
        self.student_clash_events = 0
        self.penalty_records: List[Dict[str, object]] = []
        self.max_penalty_records = 70000
        self.details_truncated = False
        self.capacity_rejected = 0

        self.validate_input()

        num_slots = len(self.slots)
        self._slot_overlap: List[List[bool]] = [[False] * num_slots for _ in range(num_slots)]
        for i in range(num_slots):
            si = self.slots[i]
            for j in range(num_slots):
                sj = self.slots[j]
                if si.day == sj.day and si.start_min < sj.end_min and sj.start_min < si.end_min:
                    self._slot_overlap[i][j] = True

        num_sec = len(self.sections)
        self._shared_students: List[List[int]] = [[0] * num_sec for _ in range(num_sec)]
        for i in range(num_sec):
            for j in range(i + 1, num_sec):
                shared = len(self.sections[i].students & self.sections[j].students)
                self._shared_students[i][j] = shared
                self._shared_students[j][i] = shared

        # Hanya ruangan yang kapasitasnya mencukupi; program berhenti jika tidak ada
        self._valid_rooms: List[List[int]] = []
        for sec_idx, sec in enumerate(self.sections):
            compatible = [i for i, r in enumerate(self.rooms) if r.capacity >= sec.student_count]
            if not compatible:
                raise ValueError(
                    f"Tidak ada ruangan dengan kapasitas >= {sec.student_count} "
                    f"untuk {sec.section_id}. Program dihentikan."
                )
            self._valid_rooms.append(compatible)
            for room_idx, room in enumerate(self.rooms):
                if room.capacity >= sec.student_count:
                    continue
                for slot_idx, slot in enumerate(self.slots):
                    self.capacity_rejected += 1
                    if len(self.penalty_records) < self.max_penalty_records:
                        self.penalty_records.append({
                            "record_type": "Penyaringan domain",
                            "evaluation_id": "",
                            "section_id": sec.section_id,
                            "conflicting_section_id": "",
                            "reason": "Kapasitas ruangan tidak mencukupi",
                            "conflict_types": "Kapasitas",
                            "candidate_room_id": room.classroom_id,
                            "candidate_building": room.building_name,
                            "candidate_room_number": room.room_number,
                            "room_capacity": room.capacity,
                            "candidate_timeslot_id": slot.timeslot_id,
                            "day": slot.day,
                            "start_time": slot.start_time,
                            "end_time": slot.end_time,
                            "candidate_cost": "",
                        })

    def validate_input(self) -> None:
        if not self.sections:
            raise ValueError("Daftar kelas (sections) tidak boleh kosong.")
        if not self.rooms:
            raise ValueError("Daftar ruangan tidak boleh kosong.")
        if not self.slots:
            raise ValueError("Daftar timeslot tidak boleh kosong.")
        if self.population_size < 10:
            raise ValueError("Ukuran populasi minimal 10.")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("Mutation rate harus berada pada rentang 0 sampai 1.")

    def create_gene(self, sec_idx: int) -> Gene:
        return Gene(
            slot_index=self.rng.randrange(len(self.slots)),
            room_index=self.rng.choice(self._valid_rooms[sec_idx]),
        )

    def create_chromosome(self) -> List[Gene]:
        return [self.create_gene(i) for i in range(len(self.sections))]

    def create_population(self) -> List[List[Gene]]:
        return [self.create_chromosome() for _ in range(self.population_size)]

    def calculate_cost(self, chromosome: List[Gene]) -> int:
        """
        Hitung biaya (penalti) kromosom.
        Hanya dua hard constraint:
          - Bentrok ruangan  : PENALTY_ROOM_CLASH = 100
          - Bentrok mahasiswa: PENALTY_STUDENT_CLASH = 10
        Penalti kapasitas TIDAK digunakan karena ruangan sudah
        dipastikan memenuhi kapasitas saat inisialisasi.
        """
        self.candidates_evaluated += 1
        evaluation_id = self.candidates_evaluated
        room_clashes = 0
        student_clashes = 0
        local_records: List[Dict[str, object]] = []

        n = len(self.sections)
        for i in range(n):
            gi = chromosome[i]
            for j in range(i + 1, n):
                gj = chromosome[j]
                if not self._slot_overlap[gi.slot_index][gj.slot_index]:
                    continue

                if self.rooms[gi.room_index].classroom_id == self.rooms[gj.room_index].classroom_id:
                    room_clashes += 1
                    self.room_clash_events += 1

                shared = self._shared_students[i][j]
                if shared > 0:
                    student_clashes += shared
                    self.student_clash_events += 1

                reasons = []
                if self.rooms[gi.room_index].classroom_id == self.rooms[gj.room_index].classroom_id:
                    reasons.append("Bentrok ruangan")
                if shared > 0:
                    reasons.append("Bentrok mahasiswa")
                if reasons:
                    slot = self.slots[gi.slot_index]
                    room = self.rooms[gi.room_index]
                    local_records.append({
                        "record_type": "Kromosom dievaluasi dan terkena penalti",
                        "evaluation_id": evaluation_id,
                        "section_id": self.sections[i].section_id,
                        "conflicting_section_id": self.sections[j].section_id,
                        "reason": "; ".join(reasons),
                        "conflict_types": "; ".join(reasons),
                        "candidate_room_id": room.classroom_id,
                        "candidate_building": room.building_name,
                        "candidate_room_number": room.room_number,
                        "room_capacity": room.capacity,
                        "candidate_timeslot_id": slot.timeslot_id,
                        "day": slot.day,
                        "start_time": slot.start_time,
                        "end_time": slot.end_time,
                        "candidate_cost": "",
                    })

        total_cost = (
            room_clashes * PENALTY_ROOM_CLASH
            + student_clashes * PENALTY_STUDENT_CLASH
        )
        remaining = self.max_penalty_records - len(self.penalty_records)
        for record in local_records[:remaining]:
            record["candidate_cost"] = total_cost
            self.penalty_records.append(record)
        if len(local_records) > remaining:
            self.details_truncated = True
        return total_cost

    def validate_solution(self, chromosome: List[Gene]) -> List[str]:
        violations: List[str] = []

        # Periksa jumlah kelas terjadwal
        if len(chromosome) != len(self.sections):
            violations.append(
                f"ERROR: Hanya {len(chromosome)} dari {len(self.sections)} kelas yang terjadwal."
            )
            return violations

        n = len(self.sections)
        for i in range(n):
            gi = chromosome[i]
            si = self.sections[i]
            ri = self.rooms[gi.room_index]
            for j in range(i + 1, n):
                gj = chromosome[j]
                if not self._slot_overlap[gi.slot_index][gj.slot_index]:
                    continue
                sj = self.sections[j]
                rj = self.rooms[gj.room_index]
                if ri.classroom_id == rj.classroom_id:
                    violations.append(f"Bentrok ruangan: {si.section_id} dan {sj.section_id}")
                if self._shared_students[i][j] > 0:
                    violations.append(f"Bentrok mahasiswa: {si.section_id} dan {sj.section_id}")

        return violations

    @staticmethod
    def fitness_from_cost(total_cost: int) -> float:
        return 1.0 / (1.0 + total_cost)

    def tournament_selection(
        self,
        population: List[List[Gene]],
        costs: List[int],
    ) -> List[Gene]:
        indices = self.rng.sample(
            range(len(population)),
            min(self.tournament_size, len(population)),
        )
        winner_idx = min(indices, key=lambda idx: costs[idx])
        return population[winner_idx][:]

    def crossover(self, a: List[Gene], b: List[Gene]) -> Tuple[List[Gene], List[Gene]]:
        if self.rng.random() > self.crossover_rate or len(a) < 3:
            return a[:], b[:]
        p1, p2 = sorted(self.rng.sample(range(1, len(a)), 2))
        return a[:p1] + b[p1:p2] + a[p2:], b[:p1] + a[p1:p2] + b[p2:]

    def mutate(self, chromosome: List[Gene]) -> None:
        for idx in range(len(chromosome)):
            if self.rng.random() < self.mutation_rate:
                old = chromosome[idx]
                if self.rng.random() < 0.65:
                    chromosome[idx] = Gene(
                        self.rng.randrange(len(self.slots)),
                        old.room_index,
                    )
                else:
                    chromosome[idx] = Gene(
                        old.slot_index,
                        self.rng.choice(self._valid_rooms[idx]),
                    )

    def evolve(self) -> Tuple[List[Gene], int, int, bool, bool, float]:
        start_time = time.perf_counter()
        deadline = start_time + self.time_limit
        timed_out = False

        pop = self.create_population()
        costs = [self.calculate_cost(c) for c in pop]

        best_idx = min(range(len(pop)), key=lambda i: costs[i])
        best_chrom = pop[best_idx][:]
        best_cost = costs[best_idx]
        gen_used = 0

        gen = 0
        while True:
            # Berhenti jika batas generasi tercapai (jika diset)
            if self.generations > 0 and gen >= self.generations:
                break
            # Berhenti jika batas waktu tercapai
            if time.perf_counter() >= deadline:
                timed_out = True
                break

            gen += 1
            gen_used = gen
            paired = sorted(zip(pop, costs), key=lambda item: item[1])
            pop = [item[0] for item in paired]
            costs = [item[1] for item in paired]

            if costs[0] < best_cost:
                best_chrom = pop[0][:]
                best_cost = costs[0]

            avg_cost = sum(costs) / len(costs)
            self.history.append({
                "generation": gen,
                "best_cost": best_cost,
                "average_cost": round(avg_cost, 2),
                "fitness": round(self.fitness_from_cost(best_cost), 6),
            })

            # Berhenti lebih awal jika jadwal valid ditemukan (cost = 0)
            if best_cost == 0:
                break

            # Elitism + crossover + mutasi
            next_pop = [c[:] for c in pop[:self.elite_count]]
            while len(next_pop) < self.population_size:
                if time.perf_counter() >= deadline:
                    timed_out = True
                    break
                p1 = self.tournament_selection(pop, costs)
                p2 = self.tournament_selection(pop, costs)
                c1, c2 = self.crossover(p1, p2)
                self.mutate(c1)
                self.mutate(c2)
                next_pop.append(c1)
                if len(next_pop) < self.population_size:
                    next_pop.append(c2)

            if timed_out:
                break

            pop = next_pop
            costs = [self.calculate_cost(c) for c in pop]

        elapsed = time.perf_counter() - start_time
        success = best_cost == 0
        return best_chrom, best_cost, gen_used, success, timed_out, elapsed


def print_report(
    s: GeneticScheduler,
    sol: List[Gene],
    best_cost: int,
    gen: int,
    success: bool,
    timed_out: bool,
    dur: float,
    violations: List[str],
    output_csv: Path,
) -> None:
    print("=" * 70)
    print("PENJADWALAN RUANG KULIAH - ALGORITMA GENETIC")
    print("=" * 70)
    print(f"Jumlah kelas paralel : {len(s.sections)}")
    print(f"Jumlah ruangan       : {len(s.rooms)}")
    print(f"Jumlah timeslot valid: {len(s.slots)}")
    print(f"Ukuran populasi      : {s.population_size}")
    maks_gen = str(s.generations) if s.generations > 0 else "Tanpa batas (berhenti jika cost=0 atau timeout)"
    print(f"Maksimum generasi    : {maks_gen}")
    print(f"Batas waktu pencarian: {s.time_limit} detik")
    print("-" * 70)
    print(f"Status pencarian     : {'JADWAL VALID' if success else 'JADWAL TERBAIK (MASIH ADA KONFLIK)'}")
    if timed_out:
        print("Keterangan           : Batas waktu 30 detik tercapai, pencarian dihentikan.")
    print(f"Kelas terjadwal      : {len(s.sections)} dari {len(s.sections)}")
    print(f"Total generasi       : {gen}")
    print(f"Skor penalti (cost)  : {best_cost}")
    print(f"Fitness terbaik      : {s.fitness_from_cost(best_cost):.6f}")
    print(f"Waktu eksekusi       : {dur:.4f} detik")
    print(f"Jumlah pelanggaran   : {len(violations)}")
    print(f"\nFile hasil disimpan  : {output_csv}")

    ordered = sorted(
        zip(s.sections, sol),
        key=lambda x: (s.slots[x[1].slot_index].day, s.slots[x[1].slot_index].start_time, s.rooms[x[1].room_index].classroom_id),
    )

    print("\nHasil jadwal:")
    header = (
        f"{'section_id':^10}  {'course_id':^9}  {'student_count':^13}  {'classroom_id':^12}  "
        f"{'building_name':^13}  {'room_number':^11}  {'room_capacity':^13}  {'timeslot_id':^11}  "
        f"{'day':<10}  {'start_time':^10}  {'end_time':^8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for sec, g in ordered:
        slot = s.slots[g.slot_index]
        room = s.rooms[g.room_index]
        print(
            f"{sec.section_id:^10}  {sec.course_id:^9}  {sec.student_count:^13}  {room.classroom_id:^12}  "
            f"{room.building_name:^13}  {room.room_number:^11}  {room.capacity:^13}  {slot.timeslot_id:^11}  "
            f"{slot.day:<10}  {slot.start_time:^10}  {slot.end_time:^8}"
        )
    print("-" * len(header))

    if success and not violations:
        print("\nVALIDASI AKHIR: Semua 25 kelas terjadwal tanpa konflik.")
    else:
        print("\nPelanggaran:")
        for v in violations[:20]:
            print(f"- {v}")


def print_history(s: GeneticScheduler) -> None:
    print("\n" + "=" * 70)
    print("STATISTIK KONVERGENSI")
    print("=" * 70)
    print(f"{'Generasi':<10} {'Best Cost':<12} {'Rata-rata':<12} {'Fitness'}")
    print("-" * 52)
    if len(s.history) <= 12:
        selected = s.history
    else:
        idxs = [0, 1, 2, 3, len(s.history) // 4, len(s.history) // 2, (3 * len(s.history)) // 4]
        idxs += list(range(len(s.history) - 5, len(s.history)))
        selected = [s.history[i] for i in sorted(set(idxs))]

    for row in selected:
        print(
            f"{int(row['generation']):<10} "
            f"{int(row['best_cost']):<12} "
            f"{row['average_cost']:<12} "
            f"{row['fitness']}"
        )


def export_results(
    output_dir: Path,
    s: GeneticScheduler,
    sol: List[Gene],
    best_cost: int,
    gen_used: int,
    success: bool,
    dur: float,
    violations: List[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    jadwal_csv = output_dir / "jadwal_optimal.csv"
    ordered = sorted(
        zip(s.sections, sol),
        key=lambda x: (s.slots[x[1].slot_index].day, s.slots[x[1].slot_index].start_time, s.rooms[x[1].room_index].classroom_id),
    )
    with jadwal_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "section_id", "course_id", "student_count", "classroom_id",
            "building_name", "room_number", "room_capacity", "timeslot_id",
            "day", "start_time", "end_time",
        ])
        for sec, g in ordered:
            slot = s.slots[g.slot_index]
            room = s.rooms[g.room_index]
            w.writerow([
                sec.section_id, sec.course_id, sec.student_count, room.classroom_id,
                room.building_name, room.room_number, room.capacity, slot.timeslot_id,
                slot.day, slot.start_time, slot.end_time,
            ])

    konv_csv = output_dir / "konvergensi_ga.csv"
    with konv_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Generasi", "Best_Cost", "Average_Cost", "Best_Fitness"])
        for row in s.history:
            w.writerow([
                int(row["generation"]),
                int(row["best_cost"]),
                row["average_cost"],
                row["fitness"],
            ])

    summary_txt = output_dir / "ringkasan_hasil.txt"
    with summary_txt.open("w", encoding="utf-8") as f:
        f.write("RINGKASAN HASIL OPTIMASI JADWAL KULIAH (GENETIC ALGORITHM)\n")
        f.write("=" * 60 + "\n")
        f.write("Dataset             : dataset_penjadwalan_25PAP\n")
        f.write(f"Timeslot Valid      : {len(s.slots)} slot\n")
        f.write(f"Status Jadwal       : {'JADWAL VALID' if success else 'JADWAL TERBAIK (MASIH ADA KONFLIK)'}\n")
        f.write(f"Generasi Berhenti   : {gen_used}\n")
        f.write(f"Waktu Eksekusi      : {dur:.4f} detik\n")
        f.write(f"Skor Penalti (Cost) : {best_cost}\n")
        f.write(f"Fitness Terbaik     : {s.fitness_from_cost(best_cost):.6f}\n")
        f.write(f"Jumlah Pelanggaran  : {len(violations)}\n")

    # Ekspor CSV tetap mandiri dan tidak memerlukan dependensi visualisasi.


def main() -> None:
    parser = argparse.ArgumentParser(description="Penjadwalan ruang kuliah dataset 25PAP dengan Genetic Algorithm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--populasi", type=int, default=80)
    parser.add_argument("--generasi", type=int, default=0)
    parser.add_argument("--mutasi", type=float, default=0.08)
    parser.add_argument("--batas-waktu", type=float, default=TIME_LIMIT_SECONDS)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    dataset_dir = base_dir / "dataset_penjadwalan_25PAP"
    sections, rooms, slots = load_dataset(dataset_dir)

    sched = GeneticScheduler(
        sections=sections,
        rooms=rooms,
        slots=slots,
        population_size=args.populasi,
        generations=args.generasi,
        mutation_rate=args.mutasi,
        time_limit=args.batas_waktu,
        seed=args.seed,
    )

    best_sol, best_cost, gen_used, success, timed_out, dur = sched.evolve()
    violations = sched.validate_solution(best_sol)

    output_dir = base_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    jadwal_csv = output_dir / "jadwal_optimal.csv"
    export_results(output_dir, sched, best_sol, best_cost, gen_used, success, dur, violations)

    summary = {
        "status": "BERHASIL" if success and not violations else "SOLUSI TERBAIK MASIH MELANGGAR",
        "kelas_total": len(sections), "kelas_terjadwal": len(best_sol),
        "mahasiswa_unik": len(set().union(*(sec.students for sec in sections))),
        "jumlah_ruangan": len(rooms), "jumlah_timeslot_valid": len(slots),
        "ukuran_populasi": sched.population_size, "generasi_dijalankan": gen_used,
        "kromosom_dievaluasi": sched.candidates_evaluated,
        "pasangan_bentrok_ruangan_seluruh_evaluasi": sched.room_clash_events,
        "pasangan_bentrok_mahasiswa_seluruh_evaluasi": sched.student_clash_events,
        "kombinasi_ditolak_kapasitas": sched.capacity_rejected,
        "cost_terbaik": best_cost, "fitness_terbaik": round(sched.fitness_from_cost(best_cost), 6),
        "jumlah_pelanggaran_validasi": len(violations), "batas_waktu_tercapai": timed_out,
        "waktu_pencarian_detik": round(dur, 6),
        "baris_detail_disimpan": len(sched.penalty_records),
        "detail_dibatasi": sched.details_truncated,
    }
    summary_csv = output_dir / "ringkasan_pengujian_ga.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    detail_csv = output_dir / "detail_kandidat_ditolak_ga.csv"
    detail_columns = ["record_type", "evaluation_id", "section_id", "conflicting_section_id",
                      "reason", "conflict_types", "candidate_room_id", "candidate_building",
                      "candidate_room_number", "room_capacity", "candidate_timeslot_id",
                      "day", "start_time", "end_time", "candidate_cost"]
    with detail_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=detail_columns)
        w.writeheader()
        w.writerows(sched.penalty_records)

    print("=" * 70)
    print("PENJADWALAN RUANG KULIAH - ALGORITMA GENETIC")
    print("=" * 70)
    print("\n[1] RINGKASAN PERMASALAHAN")
    print(f"Program menyusun jadwal untuk {len(sections)} kelas paralel menggunakan Genetic Algorithm.")
    print("\n[2] DATA PENJADWALAN")
    print(f"Jumlah kelas          : {len(sections)}")
    print(f"Jumlah ruangan        : {len(rooms)}")
    print(f"Jumlah timeslot valid : {len(slots)}")
    print(f"Jumlah mahasiswa unik : {summary['mahasiswa_unik']}")
    print("\n[3] BATASAN YANG DIPERIKSA")
    print("1. Kapasitas ruangan harus mencukupi.")
    print("2. Ruangan tidak boleh dipakai bersamaan.")
    print("3. Mahasiswa tidak boleh bentrok jadwal.")
    print("4. Semua kelas harus dijadwalkan.")
    print("\n[4] PROSES PENCARIAN GENETIC ALGORITHM")
    print(f"Ukuran populasi                  : {sched.population_size}")
    print(f"Generasi dijalankan              : {gen_used}")
    print(f"Kromosom dievaluasi              : {sched.candidates_evaluated}")
    print(f"Pasangan bentrok ruangan dinilai : {sched.room_clash_events}")
    print(f"Pasangan bentrok mahasiswa dinilai: {sched.student_clash_events}")
    print(f"Kombinasi disaring karena kapasitas: {sched.capacity_rejected}")
    print(f"Cost terbaik                     : {best_cost}")
    print(f"Waktu pencarian                  : {dur:.6f} detik")
    if timed_out:
        print("Catatan: batas waktu pencarian tercapai.")
    print("\n[5] CONTOH KANDIDAT YANG TERKENA PENALTI")
    example = next((row for row in sched.penalty_records
                    if row["record_type"] == "Kromosom dievaluasi dan terkena penalti"), None)
    if example:
        print("Genetic Algorithm menilai kromosom yang melanggar dengan penalti cost;")
        print("kandidat ini tidak otomatis ditolak, karena seleksi berlangsung lewat fitness.")
        print(f"Contoh: {example['reason']}")
        print(f"  Kelas yang diperiksa : {example['section_id']}")
        print(f"  Berkonflik dengan    : {example['conflicting_section_id']}")
        print(f"  Hari                 : {example['day']}")
        print(f"  Ruangan              : {example['candidate_room_number']} ({example['candidate_building']})")
        print(f"  Waktu kandidat       : {example['start_time']} - {example['end_time']}")
        print(f"  Cost kromosom        : {example['candidate_cost']}")
    else:
        print("Tidak ada kromosom dengan bentrok constraint yang tercatat.")
    print("\n[6] HASIL PENYELESAIAN")
    print(f"Kelas berhasil dijadwalkan : {len(best_sol)} dari {len(sections)}")
    print(f"Jumlah pelanggaran         : {len(violations)}")
    if success and not violations:
        print("\nSTATUS: BERHASIL")
        print("Permasalahan penjadwalan berhasil diselesaikan.")
    else:
        print("\nSTATUS: SOLUSI TERBAIK, MASIH ADA PELANGGARAN")
        for item in violations[:20]:
            print("-", item)
    print("\nCSV yang dibuat:")
    print(f"- {jadwal_csv}")
    print(f"- {output_dir / 'konvergensi_ga.csv'}")
    print(f"- {summary_csv}")
    print(f"- {detail_csv}")
    print_history(sched)


if __name__ == "__main__":
    main()
