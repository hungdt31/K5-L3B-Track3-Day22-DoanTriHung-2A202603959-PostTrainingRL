"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_strict_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    negatives: list[tuple[str, str, bool]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        for key in ("label", "truncated", "text", "answer"):
            if key not in row:
                raise ValueError(f"Thiếu khóa bắt buộc: {key}")
        label = row["label"]
        truncated = row["truncated"]
        text = row["text"]
        answer = row["answer"]
        if not isinstance(label, bool) or not isinstance(truncated, bool):
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not label:
            negatives.append((text, answer, truncated))

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    total = len(negatives)
    weak_fp = sum(1 for text, answer, _ in negatives if weak_verifier(text, answer) == 1.0)
    strict_fp = sum(
        1 for text, answer, truncated in negatives
        if verify_final_line(text, answer, truncated) == 1.0
    )
    return {"weak": float(weak_fp / total), "strict": float(strict_fp / total)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    required = ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated")
    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        for key in required:
            if key not in row:
                raise ValueError(f"Thiếu khóa bắt buộc: {key}")

        checkpoint = row["checkpoint"]
        family = row["family"]
        task_id = row["id"]
        text = row["text"]
        answer = row["answer"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        truncated = row["truncated"]

        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not _is_strict_nonneg_int(sample_idx):
            raise ValueError("sample_idx phải là int không âm.")
        if not isinstance(greedy, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy và truncated phải là bool.")

        if checkpoint != "dapo" or greedy:
            continue

        prev_family = id_to_family.get(task_id)
        if prev_family is not None and prev_family != family:
            raise ValueError(f"ID {task_id} xuất hiện ở nhiều family khác nhau.")
        id_to_family[task_id] = family

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id[task_id].append(delta)

    if not deltas_by_id:
        return {}

    ids_by_family: dict[str, list[str]] = defaultdict(list)
    for task_id, family in id_to_family.items():
        ids_by_family[family].append(task_id)

    result: dict[str, float] = {}
    for family in sorted(ids_by_family):
        id_means = [
            sum(deltas_by_id[task_id]) / len(deltas_by_id[task_id])
            for task_id in ids_by_family[family]
        ]
        result[family] = float(sum(id_means) / len(id_means))
    return result
