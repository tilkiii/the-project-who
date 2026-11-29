"""
Harvest module for who??.
Handles multimodal data acquisition across web, documents, OCR, media, and dialogue logs.
"""

from who.harvest.web_harvester import WebHarvester
from who.harvest.academic_harvester import AcademicHarvester
from who.harvest.document_ingestor import DocumentIngestor
from who.harvest.ocr_processor import OCRProcessor
from who.harvest.media_harvester import MediaHarvester
from who.harvest.dialogue_harvester import DialogueHarvester
from who.harvest.live_monitor import LiveMonitor
from who.harvest.social_context_ingestor import SocialContextIngestor, load_cultural_signals
from who.harvest.social_osint import SocialOSINTHunter

__all__ = [
    "WebHarvester",
    "AcademicHarvester",
    "DocumentIngestor",
    "OCRProcessor",
    "MediaHarvester",
    "DialogueHarvester",
    "LiveMonitor",
    "SocialContextIngestor",
    "load_cultural_signals",
    "SocialOSINTHunter",
]
