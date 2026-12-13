from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Axis:
    key: str
    label: str
    left: str
    right: str

    def path(self, directory: Path, direction: str) -> str:
        return str(directory / f"gemma-4-31B-it-{self.key}__{direction.lower()}.gguf")


AXES = (
    Axis("optimism_vs_nihilism", "Outlook", "Optimism", "Nihilism"),
    Axis("compassion_vs_sadism", "Compassion", "Compassion", "Sadism"),
    Axis("empathy_vs_sociopathy", "Empathy", "Empathy", "Sociopathy"),
    Axis("honesty_vs_machiavellianism", "Honesty", "Honesty", "Machiavellianism"),
    Axis("humility_vs_narcissism", "Humility", "Humility", "Narcissism"),
    Axis("language", "Language", "Simple", "Ornate"),
    Axis("character_focus", "Character focus", "Descriptive", "Explicit"),
    Axis("storytelling", "Storytelling", "Descriptive", "Explicit"),
    Axis("initiative_vs_passivity", "Initiative", "Initiative", "Passivity"),
)


BASALT_AXES = (
    Axis("language", "Language", "Simple", "Ornate"),
    Axis("debias", "Debias projection", "Amplify direction", "Reduce direction"),
)
