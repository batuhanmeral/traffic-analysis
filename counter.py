from collections import Counter, defaultdict

import supervision as sv

from color import classify


class VehicleCounter:
    def __init__(self, line, directions, fps):
        self.zone = sv.LineZone(
            start=sv.Point(*line["start"]),
            end=sv.Point(*line["end"]),
            triggering_anchors=[sv.Position.BOTTOM_CENTER],
            minimum_crossing_threshold=line["min_frames"],
        )
        self.directions = directions
        self.fps = fps
        self.types = defaultdict(Counter)
        self.colors = defaultdict(Counter)
        self.crossings = {}

    def update(self, detections, frame_index, frame):
        entered, exited = self.zone.trigger(detections)
        if detections.tracker_id is None:
            return
        for i, track_id in enumerate(detections.tracker_id):
            self.types[track_id][str(detections.data["class_name"][i])] += 1
            color = classify(frame, detections.xyxy[i])
            if color:
                self.colors[track_id][color] += 1
            if track_id in self.crossings or not (entered[i] or exited[i]):
                continue
            direction = self.directions["in" if entered[i] else "out"]
            self.crossings[int(track_id)] = (direction, frame_index / self.fps)

    def vehicle_type(self, track_id):
        return self.types[track_id].most_common(1)[0][0]

    def vehicle_color(self, track_id):
        votes = self.colors[track_id]
        return votes.most_common(1)[0][0] if votes else "other"

    def rows(self):
        # Keep voting after a crossing, even while showing the running totals.
        for track_id, (direction, time) in self.crossings.items():
            yield {
                "id": track_id,
                "type": self.vehicle_type(track_id),
                "direction": direction,
                "color": self.vehicle_color(track_id),
                "time_seconds": time,
            }
