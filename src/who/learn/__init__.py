"""
Learning and optimization module for who??.
Handles linguistic feature extraction, BERTopic temporal modeling,
temporal cognitive drift tracking, autonomous academic research, skill synthesis, and prompt template compilation.
"""

from who.learn.autonomous_researcher import AcademicResearcher, AutonomousAcademicResearcher
from who.learn.chronomics import CognitiveChronomics
from who.learn.drift_detector import TemporalDriftDetector
from who.learn.feature_extractor import FeatureExtractor
from who.learn.prompt_optimizer import PromptOptimizer
from who.learn.skill_synthesizer import SkillSynthesizer
from who.learn.topic_mapper import TopicMapper

__all__ = [
    "CognitiveChronomics",
    "TemporalDriftDetector",
    "FeatureExtractor",
    "TopicMapper",
    "AutonomousAcademicResearcher",
    "AcademicResearcher",
    "SkillSynthesizer",
    "PromptOptimizer",
]
