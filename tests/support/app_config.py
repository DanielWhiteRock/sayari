"""The in-memory configuration repository, part of the unit of work in app_extra."""

from collections.abc import Mapping, Sequence
from uuid import UUID, uuid4

from docpipe.domain import config_models as cm
from docpipe.domain import enums as en
from tests.support.app_state import ACTIVE, DRAFT, RETIRED, Repository, put


class MemoryConfig(Repository):
    @staticmethod
    def _active(status: Mapping[int, en.ConfigStatus], what: str) -> int:
        versions = [version for version, value in status.items() if value is ACTIVE]
        if not versions:
            raise LookupError(f"no active {what}")
        return max(versions)

    @staticmethod
    def _known[K, V](table: Mapping[K, V], key: K, what: str) -> V:
        if key not in table:
            raise LookupError(f"{what} {key} does not exist")
        return table[key]

    def active_ruleset(self) -> cm.Ruleset:
        return self._s.rulesets[self._active(self._s.ruleset_status, "ruleset")]

    def ruleset(self, version: int) -> cm.Ruleset:
        return self._s.rulesets.get(version) or cm.Ruleset(version=version, patterns=[])

    def active_ladder(self) -> cm.Ladder:
        return self._s.ladders[self._active(self._s.ladder_status, "ladder")]

    def ladder(self, version: int) -> cm.Ladder:
        return self._known(self._s.ladders, version, "ladder version")

    def prompt(self, prompt_id: UUID) -> cm.PromptVersion:
        return self._known(self._s.prompts, prompt_id, "prompt")

    def _find_prompt(self, name: str, **wanted: object) -> cm.PromptVersion:
        for prompt in self._s.prompts.values():
            if prompt.name == name and all(getattr(prompt, k) == v for k, v in wanted.items()):
                return prompt
        raise LookupError(f"no prompt named {name!r} with {wanted}")

    def active_prompt(self, name: str) -> cm.PromptVersion:
        return self._find_prompt(name, status=ACTIVE)

    def prompt_by_version(self, name: str, version: int) -> cm.PromptVersion:
        return self._find_prompt(name, version=version)

    def ruleset_status(self, version: int) -> en.ConfigStatus:
        return self._known(self._s.ruleset_status, version, "ruleset version")

    def ladder_status(self, version: int) -> en.ConfigStatus:
        return self._known(self._s.ladder_status, version, "ladder version")

    def create_prompt_draft(
        self, name: str, kind: en.PromptKind, template: str, created_by: str
    ) -> cm.PromptVersion:
        taken = [prompt.version for prompt in self._s.prompts.values() if prompt.name == name]
        values = {"id": uuid4(), "name": name, "kind": kind, "version": max(taken, default=0) + 1}
        prompt = cm.PromptVersion.model_validate(values | {"template": template, "status": DRAFT})
        self._s.prompts[prompt.id] = prompt
        return prompt

    def create_ruleset_draft(self, changes: cm.RulesetChanges, created_by: str) -> cm.Ruleset:
        removed = set(changes.remove_ids)
        kept = [item for item in self.active_ruleset().patterns if item.id not in removed]
        version = max(self._s.rulesets, default=0) + 1
        patterns = [item.model_copy(update={"id": uuid4()}) for item in [*kept, *changes.add]]
        draft = cm.Ruleset(version=version, patterns=patterns)
        self._s.rulesets[version], self._s.ruleset_status[version] = draft, DRAFT
        return draft

    def create_ladder_draft(self, tiers: Sequence[cm.NewTier], created_by: str) -> cm.Ladder:
        version = max(self._s.ladders, default=0) + 1
        ladder = cm.Ladder(version=version, tiers=[cm.Tier(**tier.model_dump()) for tier in tiers])
        self._s.ladders[version], self._s.ladder_status[version] = ladder, DRAFT
        return ladder

    def activate_prompt(self, prompt_id: UUID) -> None:
        target = self.prompt(prompt_id)
        for prompt in list(self._s.prompts.values()):
            if prompt.name == target.name and prompt.status is ACTIVE:
                put(self._s.prompts, prompt.id, status=RETIRED)
        put(self._s.prompts, prompt_id, status=ACTIVE)

    def _activate(self, status: dict[int, en.ConfigStatus], version: int) -> None:
        self._known(status, version, "version")
        status.update(dict.fromkeys([k for k, v in status.items() if v is ACTIVE], RETIRED))
        status[version] = ACTIVE

    def activate_ruleset(self, version: int) -> None:
        self._activate(self._s.ruleset_status, version)

    def activate_ladder(self, version: int) -> None:
        self._activate(self._s.ladder_status, version)

    def golden_cases(self, dataset: str, stage: en.Stage) -> list[cm.GoldenCase]:
        cases = self._s.golden.values()
        return [c for c in cases if c.dataset == dataset and c.target_stage is stage]

    def upsert_golden_cases(self, cases: Sequence[cm.GoldenCase]) -> int:
        for case in cases:
            key = case.id or uuid4()
            self._s.golden[key] = case.model_copy(update={"id": key})
        return len(cases)
