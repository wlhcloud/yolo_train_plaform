"""Resolve explicit, inclusive file ranges against the scanned camera timeline."""

import copy


def clean_empty_regions(config):
    """A selected, untouched drawing tool is not a configured road region."""
    config = copy.deepcopy(config)
    for direction in config.get("directions", []):
        for source in direction.get("streams", []):
            for owner in [source, *source.get("region_segments", [])]:
                if "regions" in owner:
                    owner["regions"] = {
                        role: region
                        for role, region in owner["regions"].items()
                        if any(region.get(key) for key in ("polygon", "line", "arrow"))
                    }
    return config


def segment_ranges(source, files, require_regions=False):
    segments = source.get("region_segments")
    if not segments:
        if require_regions and not source.get("regions"):
            raise ValueError("机位尚未配置主辅路区域")
        return [
            (
                0,
                len(files) - 1,
                {"name": "全部视频", "regions": source.get("regions", {})},
            )
        ]
    paths = {item["path"]: index for index, item in enumerate(files)}
    ranges, covered = [], set()
    for segment in segments:
        if (
            segment.get("start_file") not in paths
            or segment.get("end_file") not in paths
        ):
            raise ValueError("区域分段的视频已不在时间清单中，请重新选择范围")
        first, last = paths[segment["start_file"]], paths[segment["end_file"]]
        if first > last:
            raise ValueError("区域分段的结束视频不能早于开始视频")
        indices = set(range(first, last + 1))
        if covered & indices:
            raise ValueError("区域分段的视频范围重叠")
        if require_regions and not segment.get("regions"):
            raise ValueError(f"分段“{segment.get('name', '')}”尚未配置区域")
        covered.update(indices)
        ranges.append((first, last, segment))
    if covered != set(range(len(files))):
        raise ValueError("区域分段没有覆盖全部视频，请补齐范围")
    return sorted(ranges, key=lambda item: item[0])


def segment_for_file(source, files, index):
    for first, last, segment in segment_ranges(source, files):
        if first <= index <= last:
            return segment
    raise ValueError("当前视频未配置区域")


def regions_for_file(source, files, index):
    return segment_for_file(source, files, index)["regions"]


def all_roles(source):
    if source.get("region_segments"):
        return {
            role
            for segment in source["region_segments"]
            for role in segment.get("regions", {})
        }
    return set(source.get("regions", {}))


def role_coverage(source, files, coverage):
    """Intersect actual decoded coverage with the roles active in each file range."""
    if not source.get("region_segments"):
        return [
            {"road_type": role, "start": a, "end": b}
            for a, b in coverage
            for role in all_roles(source)
            if b > a
        ]
    result = []
    for first, last, segment in segment_ranges(source, files):
        for item in files[first : last + 1]:
            for a, b in coverage:
                begin, end = max(a, item["start"]), min(b, item["end"])
                if end > begin:
                    result.extend(
                        {"road_type": role, "start": begin, "end": end}
                        for role in segment["regions"]
                    )
    return result
