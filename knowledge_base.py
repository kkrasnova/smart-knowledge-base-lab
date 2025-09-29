from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, MutableMapping, Optional, Sequence, Set, Tuple


Relation = str
Node = str
PathStep = Tuple[Node, Relation, Node]


@dataclass(frozen=True)
class QueryResult:
    path: List[PathStep]

    @property
    def is_connected(self) -> bool:
        return bool(self.path)

    def pretty(self) -> str:
        if not self.path:
            return "No connection found."
        segments = [self.path[0][0]]
        for _, relation, target in self.path:
            segments.append(f"-{relation}-> {target}")
        return " ".join(segments)


class KnowledgeBase:
    def __init__(self) -> None:
        self.relations: Set[Relation] = {"is_a", "part_of", "instance_of"}
        self.classes: Set[Node] = {
            "entity",
            "living_thing",
            "organism",
            "physical_structure",
            "animal",
            "plant",
            "vertebrate",
            "invertebrate",
            "mammal",
            "bird",
            "reptile",
            "amphibian",
            "domestic_animal",
            "pet",
            "working_animal",
            "dog",
            "cat",
            "horse",
            "cow",
            "frog",
            "tail",
            "fur",
        }
        self.instances: Dict[Node, List[Node]] = {
            "dog": ["buddy", "luna", "archer"],
            "cat": ["milo", "nala", "ember"],
            "horse": ["spirit", "bella"],
            "cow": ["bessie", "clover"],
            "bird": ["eagle_one", "sparrow_two"],
            "frog": ["freddy", "lily"],
            "plant": ["oak_tree", "wheat_crop"],
            "tail": ["canine_tail", "feline_tail"],
            "fur": ["short_fur", "long_fur"],
        }
        self.graph: MutableMapping[Node, List[Tuple[Relation, Node]]] = defaultdict(list)
        self._initialize_graph()

    def find_path(
        self,
        start: Node,
        goal: Node,
        *,
        allowed_relations: Optional[Sequence[Relation]] = None,
        max_depth: int = 10,
    ) -> QueryResult:
        if start not in self.graph:
            raise KeyError(f"Unknown concept or instance: {start}")
        if goal not in self.graph:
            raise KeyError(f"Unknown concept or instance: {goal}")

        allowed: Set[Relation] = set(allowed_relations) if allowed_relations else self.relations

        queue: Deque[Tuple[Node, List[PathStep]]] = deque([(start, [])])
        visited: Set[Node] = {start}

        while queue:
            current, path = queue.popleft()
            if current == goal:
                return QueryResult(path)

            if len(path) >= max_depth:
                continue

            for relation, neighbor in self.graph[current]:
                if relation not in allowed or neighbor in visited:
                    continue
                visited.add(neighbor)
                queue.append((neighbor, path + [(current, relation, neighbor)]))

        return QueryResult([])

    def connected(
        self,
        start: Node,
        goal: Node,
        *,
        allowed_relations: Optional[Sequence[Relation]] = None,
        max_depth: int = 10,
    ) -> bool:
        return self.find_path(start, goal, allowed_relations=allowed_relations, max_depth=max_depth).is_connected

    def describe(self) -> str:
        lines = ["Knowledge base overview:"]
        lines.append(f"  Classes ({len(self.classes)}): {', '.join(sorted(self.classes))}")

        lines.append("  Instances:")
        for cls_name, examples in sorted(self.instances.items()):
            lines.append(f"    {cls_name}: {', '.join(examples)}")

        lines.append("  Relations:")
        for relation in sorted(self.relations):
            edges = [edge for edge in self._edges_of_type(relation)]
            formatted = ", ".join(f"{src}->{dst}" for src, dst in edges)
            lines.append(f"    {relation}: {formatted}")

        return "\n".join(lines)

    def _initialize_graph(self) -> None:
        for cls in self.classes:
            self.graph.setdefault(cls, [])

        subclass_edges = [
            ("living_thing", "entity"),
            ("organism", "living_thing"),
            ("physical_structure", "entity"),
            ("animal", "organism"),
            ("plant", "organism"),
            ("vertebrate", "animal"),
            ("invertebrate", "animal"),
            ("mammal", "vertebrate"),
            ("bird", "vertebrate"),
            ("reptile", "vertebrate"),
            ("amphibian", "vertebrate"),
            ("domestic_animal", "mammal"),
            ("pet", "domestic_animal"),
            ("working_animal", "domestic_animal"),
            ("dog", "pet"),
            ("cat", "pet"),
            ("horse", "working_animal"),
            ("cow", "working_animal"),
            ("frog", "amphibian"),
            ("tail", "physical_structure"),
            ("fur", "physical_structure"),
        ]

        part_edges = [
            ("dog", "tail"),
            ("tail", "fur"),
            ("cat", "fur"),
            ("horse", "tail"),
            ("cow", "tail"),
            ("mammal", "fur"),
            ("frog", "tail"),
        ]

        for child, parent in subclass_edges:
            self._add_relation("is_a", child, parent)

        for whole, part in part_edges:
            self._add_relation("part_of", part, whole)
            self._add_relation("part_of", whole, part)

        for cls_name, examples in self.instances.items():
            if cls_name not in self.classes:
                raise ValueError(f"Instance list refers to unknown class '{cls_name}'")
            for instance in examples:
                self._add_instance(cls_name, instance)

    def _add_relation(self, relation: Relation, source: Node, target: Node) -> None:
        if relation not in self.relations:
            raise ValueError(f"Unsupported relation '{relation}'")
        self.graph[source].append((relation, target))

    def _add_instance(self, cls_name: Node, instance: Node) -> None:
        self.graph.setdefault(instance, [])
        self._add_relation("instance_of", instance, cls_name)
        self.graph[cls_name].append(("instance_of", instance))

    def _edges_of_type(self, relation: Relation) -> Iterable[Tuple[Node, Node]]:
        for source, edges in self.graph.items():
            for rel, target in edges:
                if rel == relation:
                    yield source, target


def _run_cli(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Knowledge base query tool")
    subparsers = parser.add_subparsers(dest="command")

    parser_describe = subparsers.add_parser("describe", help="Print the knowledge base summary")
    parser_describe.add_argument("-v", "--verbose", action="store_true", help="Currently unused placeholder")

    parser_connected = subparsers.add_parser("connected", help="Check whether two nodes are connected")
    parser_connected.add_argument("start", help="Starting concept or instance")
    parser_connected.add_argument("goal", help="Target concept or instance")
    parser_connected.add_argument(
        "--relations",
        nargs="+",
        help="Optional list of relation names to traverse",
    )
    parser_connected.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Maximum number of edges to explore",
    )

    parser_path = subparsers.add_parser("path", help="Show one connecting path between two nodes")
    parser_path.add_argument("start", help="Starting concept or instance")
    parser_path.add_argument("goal", help="Target concept or instance")
    parser_path.add_argument(
        "--relations",
        nargs="+",
        help="Optional list of relation names to traverse",
    )
    parser_path.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Maximum number of edges to explore",
    )

    args = parser.parse_args(argv)

    kb = KnowledgeBase()

    if args.command == "describe":
        print(kb.describe())
        return 0

    if args.command in {"connected", "path"}:
        result = kb.find_path(
            args.start,
            args.goal,
            allowed_relations=args.relations,
            max_depth=args.max_depth,
        )
        if args.command == "connected":
            print("YES" if result.is_connected else "NO")
            return 0

        if result.is_connected:
            print(result.pretty())
        else:
            print(f"No path within depth {args.max_depth} using relations {args.relations or 'ALL'}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_run_cli())

