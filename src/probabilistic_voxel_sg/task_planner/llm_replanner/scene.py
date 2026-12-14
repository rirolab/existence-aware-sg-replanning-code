"""What the robot currently believes, as the planner and the prompts see it."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..model import TaskPlanningConfig


@dataclass(frozen=True)
class Scene:
    """Scene graph at one checkpoint. IDs are the labels (evaluation-2 convention).

    objects: movable object labels; structures: fixed places (counter, shelf, fridge ...);
    relations: (child, "on"|"in", parent); door_states: openable label -> "open"|"closed";
    held: label held by the gripper, if any.
    """

    objects: tuple[str, ...]
    structures: tuple[str, ...]
    relations: tuple[tuple[str, str, str], ...]
    door_states: dict = field(default_factory=dict)
    held: str | None = None
    # Containers opened since the previous checkpoint: the scene graph may not list their contents yet
    # (perception registers objects with a delay), so a needed object may still be assumed inside.
    settling: tuple = ()

    def parent_of(self, label):
        for child, relation, parent in self.relations:
            if child == label:
                return relation, parent
        return None

    def records(self):
        """(movable records, structure records, edges) for build_pddl_problem."""
        def row(label):
            record = {"object_id": label, "label": label, "existence_probability": 1.0}
            if label in self.door_states:
                record["door_state"] = self.door_states[label]
            return record
        edges = [{"child": c, "relation": r, "parent": p} for c, r, p in self.relations]
        if self.held is not None:
            edges.append({"child": self.held, "relation": "held_by", "parent": "right gripper"})
        return [row(o) for o in self.objects], [row(s) for s in self.structures], edges

    def visible(self, inspected, config: TaskPlanningConfig):
        """The scene without the contents of closed openable containers never looked into.

        A camera cannot see inside a closed refrigerator; ground-truth graphs still list
        those contents, so they are removed before the planner sees the scene.
        """
        openable = set(config.openable_receptacles)
        hidden_in = {label for label in openable
                     if self.door_states.get(label) == "closed" and label not in inspected}
        unseen = set()
        changed = True
        while changed:  # objects inside hidden objects are hidden as well
            changed = False
            for child, relation, parent in self.relations:
                if child not in unseen and (parent in unseen or (relation == "in" and parent in hidden_in)):
                    unseen.add(child)
                    changed = True
        if not unseen:
            return self
        return Scene(tuple(o for o in self.objects if o not in unseen), self.structures,
                     tuple(r for r in self.relations if r[0] not in unseen and r[2] not in unseen),
                     dict(self.door_states), None if self.held in unseen else self.held, self.settling)

    def uninspected_containers(self, inspected, config: TaskPlanningConfig):
        """Closed openable containers never looked into: contents unknown."""
        return sorted(label for label in config.openable_receptacles
                      if label in self.structures + self.objects
                      and self.door_states.get(label) == "closed" and label not in inspected)

    def open_containers(self, config: TaskPlanningConfig):
        """Open containers: contents mostly visible, but an object can be hidden behind others."""
        return sorted(label for label in config.openable_receptacles
                      if label in self.structures + self.objects and self.door_states.get(label) == "open")

    def assumable_containers(self, inspected, config: TaskPlanningConfig):
        """Closed containers never looked into, and containers opened since the previous checkpoint.

        Otherwise an open (or reclosed) container has been seen: the scene graph is trusted.
        """
        settling = set(self.settling) & set(self.open_containers(config))
        return sorted(set(self.uninspected_containers(inspected, config)) | settling)

    def prompt_json(self, config: TaskPlanningConfig, assumed=()):
        """The scene part of a user message.

        objects: {"name", "on"|"in": parent, "door": state of that parent if it has a door, "supports": [...]
        if things can go on/in it}, then the assumed objects still in effect as
        {"name", "in": container, "door": "closed", "assumed": true};
        places: {"name", "supports", "door" for containers with a door}; holding: the held object or null.
        """
        capabilities = {label: sorted(kinds) for label, kinds in config.receptacle_capabilities}
        openable = set(config.openable_receptacles)
        objects = []
        for label in self.objects:
            row = {"name": label}
            location = self.parent_of(label)
            if location is not None and label != self.held:
                row[location[0]] = location[1]
                if location[1] in openable:  # inside a container with a door: say whether it is open
                    row["door"] = self.door_states.get(location[1], "unknown")
            if capabilities.get(label):
                row["supports"] = capabilities[label]
            objects.append(row)
        objects += [{"name": obj, "in": container, "door": self.door_states.get(container, "unknown"), "assumed": True}
                    for obj, container in assumed]
        places = []
        for label in self.structures:
            row = {"name": label}
            if capabilities.get(label):
                row["supports"] = capabilities[label]
            if label in openable:
                row["door"] = self.door_states.get(label, "unknown")
                if label in self.settling and row["door"] == "open":
                    row["contents_recognized"] = False
            places.append(row)
        return {"objects": objects, "places": places, "holding": self.held}


def scene_from_snapshot(snapshot, task_objects):
    """Evaluation-2 snapshot {nodes, relations, states} -> Scene."""
    movable = set(task_objects)
    nodes = list(snapshot["nodes"])
    relations = tuple((c, r, p) for c, r, p in snapshot["relations"] if r in ("on", "in"))
    held = [c for c, r, p in snapshot["relations"] if r == "held_by"]
    return Scene(tuple(n for n in nodes if n in movable), tuple(n for n in nodes if n not in movable),
                 relations, dict(snapshot.get("states", {})), held[0] if held else None)
