"""
Vectoriseur de documents historiques - Optimisé pour RTX 2000 Ada
300 Mo de documents en ~30-45 minutes
"""

import os
from pathlib import Path
from typing import List, Dict
import PyPDF2
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pickle
import re
from typing import Tuple
from dataclasses import dataclass


@dataclass
class Footnote:
    """Représente une note de bas de page"""
    number: str
    content: str
    position: int


@dataclass
class CleaningStats:
    """Statistiques de nettoyage"""
    original_length: int
    cleaned_length: int
    removed_pages_headers: int
    removed_bibliography_entries: int
    removed_toc_entries: int
    fixed_ocr_errors: int

class HistoricalDocVectorizer:
    def __init__(self, db_path="./vector_db", model_name='intfloat/multilingual-e5-large'):
        """
        Initialise le vectoriseur avec optimisation GPU
        
        Args:
            db_path: Chemin de stockage de la base vectorielle
            model_name: Modèle d'embeddings (options ci-dessous)
        """
        print("🚀 Initialisation du vectoriseur...")
        
        # Vérification GPU
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cuda':
            print(f"✅ GPU détecté: {torch.cuda.get_device_name(0)}")
            print(f"   VRAM disponible: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("⚠️  GPU non détecté, utilisation CPU (plus lent)")
        
        # Chargement du modèle d'embeddings sur GPU
        print(f"📥 Chargement du modèle: {model_name}")
        self.model = SentenceTransformer(model_name, device=self.device)
        
        # Configuration de la base vectorielle
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="documents_historiques",
            metadata={"description": "Corpus historique (thèses, articles, cartulaires)"}
        )
        
        # Configuration du text splitter pour documents académiques
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Taille optimale pour recherche sémantique
            chunk_overlap=200,  # Overlap pour conserver le contexte
            separators=["\n\n\n", "\n\n", "\n", ". ", ".", " ", ""],
            length_function=len,
        )
        
        # Text splitter spécial pour chartes (chunks plus courts)
        self.charter_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,   # Plus court pour préserver cohérence latin/français
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", ".", ";", " "],
            length_function=len,
        )
        
        # Text splitter pour cartulaires (structure éditoriale)
        self.cartulary_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,   # Intermédiaire : assez long pour actes complets
            chunk_overlap=100, # Moins d'overlap pour éviter duplication
            separators=["\n\n\n", "\n\n", "\n", ". ", ".", " "],
            length_function=len,
        )
        
        # Gestion des notes de bas de page
        self.process_footnotes = True  # Activé pour articles/thèses
        
        # Nettoyage intelligent du texte
        self.enable_text_cleaning = True  # Activé par défaut
        
        # Statistiques
        self.stats = {
            'files_processed': 0,
            'total_chunks': 0,
            'failed_files': [],
            'cleaning_stats': [],
            'ocr_processed': 0,  # Nombre de PDFs OCRisés
            'text_pdfs': 0       # Nombre de PDFs texte natif
        }
        
        # Statistiques
        self.stats = {
            'files_processed': 0,
            'total_chunks': 0,
            'failed_files': []
        }
    
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """
        Extrait le texte d'un PDF avec détection automatique et OCR si nécessaire
        """
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                
                # Extraire le texte de toutes les pages
                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                # Vérifier si le PDF contient du texte réel
                text_cleaned = text.strip()
                
                # Heuristique : si très peu de texte (<100 chars pour un PDF de plusieurs pages)
                # ou taux de caractères invalides élevé, c'est probablement un PDF image
                if len(text_cleaned) < 100 or self._is_likely_scanned_pdf(text_cleaned, len(reader.pages)):
                    print(f"   ⚠️  PDF scanné détecté, lancement de l'OCR...")
                    text = self._ocr_pdf(pdf_path)
            
            return text
        except Exception as e:
            print(f"❌ Erreur lecture {pdf_path.name}: {e}")
            self.stats['failed_files'].append(str(pdf_path))
            return ""
    
    def _is_likely_scanned_pdf(self, text: str, num_pages: int) -> bool:
        """
        Détermine si un PDF est probablement scanné (image) plutôt que texte natif
        
        Args:
            text: Texte extrait
            num_pages: Nombre de pages du PDF
            
        Returns:
            True si probablement scanné
        """
        # Critère 1 : Très peu de texte pour le nombre de pages
        avg_chars_per_page = len(text) / num_pages if num_pages > 0 else 0
        if avg_chars_per_page < 50:  # Moins de 50 caractères par page
            return True
        
        # Critère 2 : Taux élevé de caractères non-imprimables ou bizarres
        if len(text) > 0:
            printable_chars = sum(c.isprintable() or c.isspace() for c in text)
            printable_ratio = printable_chars / len(text)
            if printable_ratio < 0.8:  # Moins de 80% de caractères valides
                return True
        
        # Critère 3 : Absence de mots cohérents (beaucoup de caractères isolés)
        words = text.split()
        if len(words) > 0:
            long_words = sum(1 for w in words if len(w) > 3)
            long_words_ratio = long_words / len(words)
            if long_words_ratio < 0.5:  # Moins de 50% de mots > 3 caractères
                return True
        
        return False
    
    def _ocr_pdf(self, pdf_path: Path) -> str:
        """
        Effectue l'OCR sur un PDF scanné
        
        Args:
            pdf_path: Chemin du PDF à OCRiser
            
        Returns:
            Texte extrait par OCR
        """
        try:
            import pdf2image
            import pytesseract
            from PIL import Image
            
            # Convertir le PDF en images
            print(f"   📸 Conversion PDF → Images...")
            images = pdf2image.convert_from_path(
                pdf_path,
                dpi=300,  # Haute résolution pour meilleur OCR
                fmt='png'
            )
            
            print(f"   🔍 OCR de {len(images)} pages...")
            
            # Déterminer la langue d'OCR selon le type de document
            ocr_lang = 'fra+lat'  # Français + Latin par défaut
            
            # Si c'est un cartulaire ou une charte, privilégier le latin
            if 'cartulaire' in str(pdf_path).lower() or 'charte' in str(pdf_path).lower():
                ocr_lang = 'lat+fra'  # Latin en priorité
            
            # OCR de chaque page
            ocr_text = ""
            for i, image in enumerate(images, 1):
                try:
                    # Prétraitement de l'image pour améliorer l'OCR
                    image_processed = self._preprocess_image_for_ocr(image)
                    
                    # OCR avec Tesseract
                    page_text = pytesseract.image_to_string(
                        image_processed,
                        lang=ocr_lang,
                        config='--psm 6'  # Assume uniform block of text
                    )
                    
                    ocr_text += page_text + "\n\n"
                    
                    if i % 10 == 0:
                        print(f"      → {i}/{len(images)} pages traitées")
                
                except Exception as e:
                    print(f"      ⚠️  Erreur OCR page {i}: {e}")
                    continue
            
            print(f"   ✅ OCR terminé : {len(ocr_text)} caractères extraits")
            return ocr_text
        
        except ImportError:
            print(f"   ❌ Bibliothèques OCR manquantes (pdf2image, pytesseract)")
            print(f"      Installez-les : pip install pdf2image pytesseract pillow")
            print(f"      Et Tesseract : sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-lat")
            return ""
        except Exception as e:
            print(f"   ❌ Erreur OCR: {e}")
            return ""
    
    def _preprocess_image_for_ocr(self, image):
        """
        Prétraite une image pour améliorer la qualité de l'OCR
        
        Args:
            image: Image PIL
            
        Returns:
            Image prétraitée
        """
        try:
            from PIL import ImageEnhance, ImageFilter
            import numpy as np
            
            # Convertir en niveaux de gris
            image = image.convert('L')
            
            # Augmenter le contraste
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)
            
            # Augmenter la netteté
            image = image.filter(ImageFilter.SHARPEN)
            
            # Binarisation (seuillage)
            # Convertir en array numpy pour traitement
            img_array = np.array(image)
            threshold = 128
            img_array = np.where(img_array > threshold, 255, 0).astype(np.uint8)
            
            # Reconvertir en image PIL
            from PIL import Image as PILImage
            image = PILImage.fromarray(img_array)
            
            return image
        except Exception as e:
            # En cas d'erreur, retourner l'image originale
            print(f"      ⚠️  Erreur prétraitement image: {e}")
            return image
    
    def clean_text_intelligently(self, text: str, document_type: str) -> Tuple[str, Dict]:
        """
        Nettoie intelligemment le texte selon son type
        
        Args:
            text: Texte à nettoyer
            document_type: 'academic', 'charter', 'cartulary'
            
        Returns:
            (texte_nettoyé, stats_nettoyage)
        """
        original_length = len(text)
        
        if document_type == 'academic':
            # Nettoyage complet pour documents académiques
            text = self._remove_bibliography_section(text)
            text = self._remove_headers_footers(text)
            text = self._remove_table_of_contents(text)
            text = self._fix_ocr_errors(text)
            text = self._normalize_whitespace(text)
        
        elif document_type in ['charter', 'cartulary']:
            # Nettoyage léger pour sources primaires
            text = self._fix_ocr_errors(text)
            text = self._normalize_whitespace(text)
        
        return text, {
            'original_length': original_length,
            'cleaned_length': len(text),
            'reduction_percent': (1 - len(text)/original_length) * 100 if original_length > 0 else 0
        }
    
    def _remove_bibliography_section(self, text: str) -> str:
        """Supprime la section bibliographie complète"""
        biblio_markers = [
            r'\n\s*(?:BIBLIOGRAPHIE|BIBLIOGRAPHY|RÉFÉRENCES|REFERENCES|SOURCES)\s*\n',
        ]
        
        for marker in biblio_markers:
            match = re.search(marker, text, re.IGNORECASE)
            if match:
                # Tout supprimer après ce marqueur
                text = text[:match.start()]
                break
        
        # Supprimer aussi les entrées bibliographiques isolées
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Pattern: Nom, Prénom, Titre, Lieu, Éditeur, Année
            is_biblio = re.match(
                r'^\s*\d+\.\s+[A-Z][a-zéèêàâ]+,\s+[A-Z][a-zéèêàâ]+,\s+.+?,\s+[A-Z][a-zéèêàâ]+,\s+.+?,\s+\d{4}',
                line
            )
            
            # Pattern: DOI, ISBN
            is_identifier = re.match(r'^\s*(?:DOI|ISBN|ISSN):', line)
            
            if not (is_biblio or is_identifier):
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _remove_headers_footers(self, text: str) -> str:
        """Supprime les en-têtes et pieds de page répétés"""
        lines = text.split('\n')
        
        # Détecter les lignes répétées (probablement des en-têtes)
        from collections import Counter
        short_lines = [line.strip() for line in lines if 10 < len(line.strip()) < 100]
        line_counts = Counter(short_lines)
        repeated_headers = {line for line, count in line_counts.items() if count > 3}
        
        cleaned_lines = []
        for line in lines:
            line_stripped = line.strip()
            
            # Ignorer les en-têtes répétés
            if line_stripped in repeated_headers:
                continue
            
            # Ignorer les numéros de page seuls
            if re.match(r'^\s*\d{1,4}\s*
        """
        Extrait et intègre les notes de bas de page au texte
        
        Returns:
            (texte_enrichi, métadonnées_notes)
        """
        # Détecter section des notes
        notes_markers = [
            r'\n\s*(?:NOTES?|Notes de bas de page|Footnotes?|References)\s*\n',
        ]
        
        notes_section_start = None
        for marker in notes_markers:
            match = re.search(marker, text, re.IGNORECASE)
            if match:
                notes_section_start = match.end()
                break
        
        if not notes_section_start:
            # Pas de notes détectées
            return text, {'has_footnotes': False, 'count': 0}
        
        # Séparer texte principal et notes
        main_text = text[:notes_section_start]
        notes_section = text[notes_section_start:]
        
        # Extraire les notes individuelles
        # Pattern: numéro. texte (jusqu'au prochain numéro)
        footnotes = {}
        note_pattern = r'^(\d+)\.\s+(.+?)(?=^\d+\.|$)'
        matches = re.finditer(note_pattern, notes_section, re.MULTILINE | re.DOTALL)
        
        for match in matches:
            num = match.group(1)
            content = match.group(2).strip()
            # Limiter la longueur pour ne pas surcharger
            if len(content) > 300:
                content = content[:300] + "..."
            footnotes[num] = content
        
        if not footnotes:
            return text, {'has_footnotes': False, 'count': 0}
        
        # Intégrer les notes dans le texte principal
        # Remplacer [N] par [N: contenu]
        enriched_text = main_text
        for num, content in footnotes.items():
            # Pattern flexible pour les renvois
            patterns = [
                rf'\[{num}\]',
                rf'\({num}\)',
                rf'(?<!\d){num}(?!\d)'  # Numéro isolé (avec précaution)
            ]
            
            replacement = f"[Note {num}: {content}]"
            
            for pattern in patterns[:1]:  # Utiliser surtout [N]
                enriched_text = re.sub(pattern, replacement, enriched_text, count=1)
        
        return enriched_text, {
            'has_footnotes': True,
            'count': len(footnotes),
            'numbers': list(footnotes.keys())
        }
    
    def detect_charter_language(self, text: str) -> Dict[str, float]:
        """
        Détecte la proportion de latin vs français dans un texte
        Utile pour les chartes médiévales mixtes
        """
        # Mots latins courants dans les chartes
        latin_markers = {
            'ego', 'nos', 'dei', 'gratia', 'rex', 'ecclesia', 'deus',
            'dominus', 'sanctus', 'anno', 'et', 'in', 'ad', 'de', 'pro',
            'cum', 'quod', 'qui', 'quae', 'hoc', 'est', 'sit', 'sunt',
            'fuit', 'habeo', 'facio', 'dico', 'volo', 'omnis', 'totus',
            'carta', 'notum', 'presentibus', 'testibus', 'sigillum',
            'donatio', 'concessio', 'perpetuum', 'hereditarius'
        }
        
        # Mots français anciens courants
        french_markers = {
            'le', 'la', 'les', 'de', 'des', 'du', 'un', 'une',
            'et', 'en', 'pour', 'par', 'avec', 'tous', 'tout',
            'nous', 'je', 'vous', 'qui', 'que', 'dont', 'est', 'sont',
            'fut', 'faire', 'dire', 'avoir', 'donner', 'tenir',
            'seigneur', 'dame', 'comte', 'roi', 'eglise', 'charte',
            'donne', 'octroi', 'confirme', 'presente', 'tesmoing'
        }
        
        words = text.lower().split()
        total = len(words)
        
        if total == 0:
            return {'latin': 0.0, 'french': 0.0, 'mixed': True}
        
        latin_count = sum(1 for w in words if w in latin_markers)
        french_count = sum(1 for w in words if w in french_markers)
        
        latin_ratio = latin_count / total
        french_ratio = french_count / total
        
        # Considéré comme mixte si les deux langues > 10%
        is_mixed = latin_ratio > 0.1 and french_ratio > 0.1
        
        return {
            'latin': latin_ratio,
            'french': french_ratio,
            'mixed': is_mixed,
            'dominant': 'latin' if latin_ratio > french_ratio else 'french'
        }
    
    def preprocess_charter(self, text: str) -> str:
        """
        Prétraitement spécifique pour chartes médiévales
        - Normalisation caractères anciens
        - Expansion abréviations courantes
        """
        # Caractères anciens → modernes
        char_replacements = {
            'ſ': 's',  # s long
            'æ': 'ae',
            'œ': 'oe',
            'ẽ': 'em',
            'ã': 'an',
            'õ': 'on',
            'ꝰ': 'us',
            'ꝑ': 'per',
            'ꝓ': 'pro',
            'ꝙ': 'que',
            '&': 'et'
        }
        
        for old, new in char_replacements.items():
            text = text.replace(old, new)
        
        # Abréviations latines courantes
        abbreviations = {
            'xp̄i': 'christi',
            'xp̄o': 'christo',
            'dñs': 'dominus',
            'dñi': 'domini',
            'dño': 'domino',
            'ecc̄a': 'ecclesia',
            'sc̄s': 'sanctus',
            'sc̄i': 'sancti',
            'sc̄o': 'sancto'
        }
        
        for abbr, full in abbreviations.items():
            text = text.replace(abbr, full)
        
        return text
    
    def preprocess_cartulary(self, text: str) -> Tuple[str, List[Dict]]:
        """
        Prétraitement pour cartulaires avec extraction de métadonnées éditoriales
        Returns: (texte nettoyé, liste des actes détectés avec numéros)
        """
        # 1. Normalisation de base
        text = self.preprocess_charter(text)
        
        # 2. Détection des numéros d'actes
        # Patterns courants: [123], (123), N° 123, Acte 123, etc.
        act_patterns = [
            r'\[(\d+)\]',           # [123]
            r'\((\d+)\)',           # (123)
            r'N°\s*(\d+)',          # N° 123
            r'Acte\s+(\d+)',        # Acte 123
            r'Charte\s+(\d+)',      # Charte 123
            r'^(\d+)\.',            # Début de ligne: 123.
            r'^\s*(\d+)\s*\n',      # Numéro seul sur une ligne
        ]
        
        acts_found = []
        for pattern in act_patterns:
            matches = re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE)
            for match in matches:
                act_num = match.group(1)
                position = match.start()
                acts_found.append({
                    'number': act_num,
                    'position': position,
                    'pattern': pattern
                })
        
        # Trier par position
        acts_found.sort(key=lambda x: x['position'])
        
        # 3. Identification des notes éditoriales à supprimer
        # Entre crochets [], entre parenthèses avec mots clés éditoriaux
        editorial_patterns = [
            r'\[(?:fol|f)\.\s*\d+[rv]?\]',  # [fol. 123r]
            r'\[(?:sic|!)\]',                # [sic] [!]
            r'\((?:éd|ed)\.\s+[^\)]+\)',    # (éd. Dupont)
            r'\[\.{3}\]',                    # [...] lacune
        ]
        
        cleaned_text = text
        for pattern in editorial_patterns:
            cleaned_text = re.sub(pattern, '', cleaned_text)
        
        return cleaned_text, acts_found
    
    def detect_cartulary_metadata(self, text: str, filename: str) -> Dict:
        """
        Extrait les métadonnées spécifiques d'un cartulaire
        """
        metadata = {
            'is_cartulary': True,
            'total_acts_estimated': 0,
            'date_range': [],
            'institution': None
        }
        
        # Détecter l'institution dans le nom du fichier ou le texte
        institutions_keywords = {
            'saint-denis': ['saint-denis', 'sancti dionysii', 's. denis'],
            'cluny': ['cluny', 'cluniacensis', 'cluniacense'],
            'chartres': ['chartres', 'carnotensis'],
            'reims': ['reims', 'remensis'],
            'notre-dame': ['notre-dame', 'beate marie']
        }
        
        filename_lower = filename.lower()
        text_sample = text[:2000].lower()  # Premier échantillon
        
        for institution, keywords in institutions_keywords.items():
            if any(kw in filename_lower or kw in text_sample for kw in keywords):
                metadata['institution'] = institution
                break
        
        # Estimation du nombre d'actes (patterns de numérotation)
        act_numbers = re.findall(r'(?:\[|N°\s*|Acte\s+)(\d+)', text[:10000])
        if act_numbers:
            metadata['total_acts_estimated'] = max([int(n) for n in act_numbers])
        
        # Détection de plage de dates (si mentionné en intro)
        intro_dates = re.findall(r'(\d{3,4})\s*[-–]\s*(\d{3,4})', text[:5000])
        if intro_dates:
            metadata['date_range'] = [intro_dates[0][0], intro_dates[0][1]]
        
        return metadata
        """
        Lit un fichier texte avec détection d'encodage
        """
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        for encoding in encodings:
            try:
                return txt_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        print(f"❌ Impossible de décoder {txt_path.name}")
        self.stats['failed_files'].append(str(txt_path))
        return ""
    
    def process_document(self, file_path: Path) -> int:
        """
        Traite un document individuel avec nettoyage et support des notes
        Returns: nombre de chunks créés
        """
        # Extraction du texte
        if file_path.suffix.lower() == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_path.suffix.lower() in ['.txt', '.md']:
            text = self.extract_text_from_txt(file_path)
        else:
            print(f"⏭️  Format non supporté: {file_path.suffix}")
            return 0
        
        if not text or len(text) < 100:
            print(f"⚠️  Document vide ou trop court: {file_path.name}")
            return 0
        
        # Détection du type de document
        is_cartulary = 'cartulaire' in file_path.parts or 'cartulary' in file_path.parts
        is_charter = 'charte' in file_path.parts or (not is_cartulary and 'charter' in file_path.parts)
        is_academic = not (is_charter or is_cartulary)  # Articles, thèses
        
        # NETTOYAGE INTELLIGENT
        cleaning_stats = None
        if self.enable_text_cleaning:
            if is_academic:
                text, cleaning_stats = self.clean_text_intelligently(text, 'academic')
            elif is_charter:
                text, cleaning_stats = self.clean_text_intelligently(text, 'charter')
            elif is_cartulary:
                text, cleaning_stats = self.clean_text_intelligently(text, 'cartulary')
            
            # Enregistrer les stats
            if cleaning_stats:
                self.stats['cleaning_stats'].append({
                    'file': file_path.name,
                    'stats': cleaning_stats
                })
        
        # Gestion des notes de bas de page pour documents académiques
        footnote_metadata = {'has_footnotes': False, 'count': 0}
        if is_academic and self.process_footnotes:
            text, footnote_metadata = self.extract_and_integrate_footnotes(text)
        
        # Prétraitement et sélection du splitter
        cartulary_metadata = None
        acts_info = None
        
        if is_cartulary:
            text, acts_info = self.preprocess_cartulary(text)
            cartulary_metadata = self.detect_cartulary_metadata(text, file_path.name)
            lang_info = self.detect_charter_language(text[:5000])  # Échantillon
            splitter = self.cartulary_splitter
        elif is_charter:
            text = self.preprocess_charter(text)
            lang_info = self.detect_charter_language(text)
            splitter = self.charter_splitter
        else:
            lang_info = None
            splitter = self.splitter
        
        # Découpage en chunks
        chunks = splitter.split_text(text)
        
        if not chunks:
            return 0
        
        # Génération des embeddings (GPU accéléré)
        embeddings = self.model.encode(
            chunks,
            batch_size=32,  # Optimisé pour 8GB VRAM
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        # Préparation des métadonnées enrichies
        ids = [f"{file_path.stem}_{i}_{hash(chunk)%10000}" for i, chunk in enumerate(chunks)]
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            metadata = {
                "source": str(file_path),
                "filename": file_path.name,
                "chunk_id": i,
                "total_chunks": len(chunks),
                "file_type": file_path.suffix[1:],
                "is_charter": is_charter,
                "is_cartulary": is_cartulary,
                "is_academic": is_academic,
                "was_cleaned": self.enable_text_cleaning
            }
            
            # Métadonnées des notes (pour documents académiques)
            if is_academic and footnote_metadata['has_footnotes']:
                # Compter les notes présentes dans ce chunk
                chunk_notes = re.findall(r'\[Note (\d+):', chunk)
                metadata.update({
                    'has_footnotes': len(chunk_notes) > 0,
                    'footnote_count': len(chunk_notes),
                    'footnote_numbers': ','.join(chunk_notes) if chunk_notes else None
                })
            
            # Métadonnées linguistiques pour chartes et cartulaires
            if (is_charter or is_cartulary) and lang_info:
                metadata.update({
                    "latin_ratio": round(lang_info['latin'], 3),
                    "french_ratio": round(lang_info['french'], 3),
                    "is_mixed": lang_info['mixed'],
                    "dominant_lang": lang_info['dominant']
                })
            
            # Métadonnées spécifiques aux cartulaires
            if is_cartulary and cartulary_metadata:
                metadata.update({
                    "institution": cartulary_metadata.get('institution'),
                    "estimated_total_acts": cartulary_metadata.get('total_acts_estimated'),
                    "date_range": str(cartulary_metadata.get('date_range', [])) if cartulary_metadata.get('date_range') else None
                })
                
                # Tenter d'identifier le numéro d'acte pour ce chunk
                if acts_info:
                    chunk_start_pos = sum(len(c) for c in chunks[:i])
                    # Trouver l'acte le plus proche avant ce chunk
                    relevant_acts = [a for a in acts_info if a['position'] <= chunk_start_pos]
                    if relevant_acts:
                        current_act = relevant_acts[-1]
                        metadata['act_number'] = current_act['number']
            
            metadatas.append(metadata)
        
        # Ajout à la base vectorielle
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )
        
        return len(chunks)
    
    def process_directory(self, directory_path: str, extensions: List[str] = None, incremental: bool = True):
        """
        Traite tous les documents d'un répertoire et ses sous-répertoires
        
        Args:
            directory_path: Chemin du répertoire contenant les documents
            extensions: Liste d'extensions à traiter (défaut: .pdf, .txt, .md)
            incremental: Si True, ne traite que les nouveaux fichiers ou fichiers modifiés
        """
        if extensions is None:
            extensions = ['.pdf', '.txt', '.md']
        
        directory = Path(directory_path)
        if not directory.exists():
            raise ValueError(f"Le répertoire {directory_path} n'existe pas")
        
        # Collecte des fichiers
        files = []
        for ext in extensions:
            files.extend(directory.rglob(f"*{ext}"))
        
        print(f"\n📚 {len(files)} fichiers trouvés")
        print(f"📂 Extensions: {', '.join(extensions)}")
        print(f"🔧 Device: {self.device.upper()}")
        
        # Gestion incrémentale
        if incremental:
            files = self._filter_files_for_incremental_update(files)
            print(f"🔄 Mode incrémental: {len(files)} fichiers à traiter")
        
        if not files:
            print(f"\n✅ Aucun nouveau fichier à traiter")
            return
        
        print()
        
        # Traitement avec barre de progression
        for file_path in tqdm(files, desc="Vectorisation", unit="fichier"):
            chunks_count = self.process_document(file_path)
            
            if chunks_count > 0:
                self.stats['files_processed'] += 1
                self.stats['total_chunks'] += chunks_count
                tqdm.write(f"✓ {file_path.name}: {chunks_count} chunks")
                
                # Enregistrer le fichier comme traité
                if incremental:
                    self._mark_file_as_processed(file_path)
        
        # Affichage des statistiques finales
        self._print_stats()
        
        # Afficher stats de nettoyage si disponibles
        if self.stats['cleaning_stats']:
            self._print_cleaning_stats()
    
    def _get_file_hash(self, file_path: Path) -> str:
        """
        Calcule un hash unique pour un fichier basé sur son chemin, taille et date de modification
        
        Args:
            file_path: Chemin du fichier
            
        Returns:
            Hash unique du fichier
        """
        import hashlib
        
        stat = file_path.stat()
        # Hash basé sur : chemin + taille + date de modification
        hash_input = f"{file_path.absolute()}_{stat.st_size}_{stat.st_mtime}"
        return hashlib.md5(hash_input.encode()).hexdigest()
    
    def _get_processed_files_registry(self) -> Dict[str, str]:
        """
        Récupère le registre des fichiers déjà traités
        
        Returns:
            Dictionnaire {chemin_fichier: hash}
        """
        registry_file = Path(self.collection.name + "_registry.json")
        
        if registry_file.exists():
            import json
            try:
                with open(registry_file, 'r') as f:
                    return json.load(f)
            except:
                return {}
        
        return {}
    
    def _save_processed_files_registry(self, registry: Dict[str, str]):
        """
        Sauvegarde le registre des fichiers traités
        
        Args:
            registry: Dictionnaire {chemin_fichier: hash}
        """
        import json
        registry_file = Path(self.collection.name + "_registry.json")
        
        with open(registry_file, 'w') as f:
            json.dump(registry, f, indent=2)
    
    def _filter_files_for_incremental_update(self, files: List[Path]) -> List[Path]:
        """
        Filtre les fichiers pour ne garder que ceux qui sont nouveaux ou modifiés
        
        Args:
            files: Liste de tous les fichiers trouvés
            
        Returns:
            Liste des fichiers à traiter
        """
        registry = self._get_processed_files_registry()
        files_to_process = []
        
        for file_path in files:
            file_key = str(file_path.absolute())
            current_hash = self._get_file_hash(file_path)
            
            # Si le fichier n'est pas dans le registre ou si son hash a changé
            if file_key not in registry or registry[file_key] != current_hash:
                files_to_process.append(file_path)
        
        return files_to_process
    
    def _mark_file_as_processed(self, file_path: Path):
        """
        Marque un fichier comme traité dans le registre
        
        Args:
            file_path: Chemin du fichier traité
        """
        registry = self._get_processed_files_registry()
        file_key = str(file_path.absolute())
        file_hash = self._get_file_hash(file_path)
        
        registry[file_key] = file_hash
        self._save_processed_files_registry(registry)
    
    def remove_document(self, file_path: Path) -> int:
        """
        Supprime tous les chunks d'un document de la base vectorielle
        
        Args:
            file_path: Chemin du fichier à supprimer
            
        Returns:
            Nombre de chunks supprimés
        """
        file_key = str(file_path.absolute())
        
        print(f"\n🗑️  Suppression de {file_path.name}...")
        
        try:
            # Récupérer tous les chunks du fichier
            results = self.collection.get(
                where={"source": file_key}
            )
            
            if not results['ids']:
                print(f"   ⚠️  Aucun chunk trouvé pour ce fichier")
                return 0
            
            # Supprimer les chunks
            self.collection.delete(ids=results['ids'])
            
            # Retirer du registre
            registry = self._get_processed_files_registry()
            if file_key in registry:
                del registry[file_key]
                self._save_processed_files_registry(registry)
            
            print(f"   ✅ {len(results['ids'])} chunks supprimés")
            return len(results['ids'])
        
        except Exception as e:
            print(f"   ❌ Erreur lors de la suppression: {e}")
            return 0
    
    def list_processed_files(self) -> List[Dict]:
        """
        Liste tous les fichiers actuellement dans la base vectorielle
        
        Returns:
            Liste de dictionnaires avec infos sur chaque fichier
        """
        # Récupérer toutes les métadonnées
        all_metadata = self.collection.get()
        
        # Grouper par fichier source
        files_info = {}
        for metadata in all_metadata['metadatas']:
            source = metadata.get('source')
            filename = metadata.get('filename')
            
            if source not in files_info:
                files_info[source] = {
                    'source': source,
                    'filename': filename,
                    'chunks': 0,
                    'is_academic': metadata.get('is_academic', False),
                    'is_charter': metadata.get('is_charter', False),
                    'is_cartulary': metadata.get('is_cartulary', False)
                }
            
            files_info[source]['chunks'] += 1
        
        return list(files_info.values())
    
    def sync_directory(self, directory_path: str, extensions: List[str] = None):
        """
        Synchronise la base avec un répertoire :
        - Ajoute les nouveaux fichiers
        - Met à jour les fichiers modifiés
        - Supprime les fichiers qui n'existent plus
        
        Args:
            directory_path: Chemin du répertoire à synchroniser
            extensions: Liste d'extensions (défaut: .pdf, .txt, .md)
        """
        if extensions is None:
            extensions = ['.pdf', '.txt', '.md']
        
        directory = Path(directory_path)
        
        print(f"\n{'='*70}")
        print(f"🔄 SYNCHRONISATION DU RÉPERTOIRE")
        print(f"{'='*70}\n")
        
        # 1. Collecter les fichiers actuels sur le disque
        current_files = []
        for ext in extensions:
            current_files.extend(directory.rglob(f"*{ext}"))
        
        current_files_set = {str(f.absolute()) for f in current_files}
        
        print(f"📂 Fichiers sur disque: {len(current_files)}")
        
        # 2. Lister les fichiers dans la base
        processed_files = self.list_processed_files()
        processed_files_set = {f['source'] for f in processed_files}
        
        print(f"💾 Fichiers dans la base: {len(processed_files)}")
        
        # 3. Identifier les changements
        # Fichiers à supprimer (dans la base mais plus sur disque)
        to_remove = processed_files_set - current_files_set
        
        # Fichiers à ajouter/mettre à jour
        to_process = current_files
        
        print(f"\n📊 Analyse des changements:")
        print(f"   À supprimer: {len(to_remove)}")
        
        # 4. Supprimer les fichiers obsolètes
        if to_remove:
            print(f"\n🗑️  Suppression des fichiers obsolètes...")
            for file_path_str in to_remove:
                file_path = Path(file_path_str)
                self.remove_document(file_path)
        
        # 5. Traiter les nouveaux/modifiés (mode incrémental)
        print(f"\n📥 Traitement des fichiers nouveaux/modifiés...")
        self.process_directory(directory_path, extensions, incremental=True)
        
        print(f"\n✅ Synchronisation terminée")
        print(f"{'='*70}\n")
    
    def _print_cleaning_stats(self):
        """Affiche les statistiques de nettoyage"""
        if not self.stats['cleaning_stats']:
            return
        
        print("\n" + "="*60)
        print("🧹 STATISTIQUES DE NETTOYAGE")
        print("="*60)
        
        total_original = sum(s['stats']['original_length'] for s in self.stats['cleaning_stats'])
        total_cleaned = sum(s['stats']['cleaned_length'] for s in self.stats['cleaning_stats'])
        avg_reduction = (1 - total_cleaned / total_original) * 100 if total_original > 0 else 0
        
        print(f"Texte original:  {total_original:,} caractères")
        print(f"Texte nettoyé:   {total_cleaned:,} caractères")
        print(f"Réduction moyenne: {avg_reduction:.1f}%")
        print(f"\n✅ Supprimé: bibliographies, en-têtes, TDM")
        print(f"✅ Corrigé: erreurs OCR, ligatures, espaces")
        print(f"✅ Préservé: dates historiques, contenu principal")
        print("="*60 + "\n")
    
    def _print_stats(self):
        """Affiche les statistiques de traitement"""
        print("\n" + "="*60)
        print("📊 STATISTIQUES DE VECTORISATION")
        print("="*60)
        print(f"✅ Fichiers traités: {self.stats['files_processed']}")
        print(f"📝 Total de chunks: {self.stats['total_chunks']}")
        print(f"📍 Vecteurs dans la DB: {self.collection.count()}")
        
        # Stats PDFs
        if self.stats['text_pdfs'] > 0 or self.stats['ocr_processed'] > 0:
            print(f"\n📄 PDFs:")
            print(f"   Texte natif: {self.stats['text_pdfs']}")
            print(f"   OCRisés:     {self.stats['ocr_processed']}")
        
        if self.stats['failed_files']:
            print(f"\n❌ Fichiers échoués ({len(self.stats['failed_files'])}):")
            for f in self.stats['failed_files'][:5]:
                print(f"   - {f}")
            if len(self.stats['failed_files']) > 5:
                print(f"   ... et {len(self.stats['failed_files'])-5} autres")
        print("="*60 + "\n")
    
    def search(self, query: str, n_results: int = 5, filter_metadata: Dict = None):
        """
        Recherche sémantique dans le corpus
        
        Args:
            query: Question ou recherche
            n_results: Nombre de résultats
            filter_metadata: Filtres sur les métadonnées 
                Ex: {"is_charter": True}
                Ex: {"is_cartulary": True}
                Ex: {"institution": "saint-denis"}
                Ex: {"dominant_lang": "latin"}
                Ex: {"file_type": "pdf"}
        """
        # Génération de l'embedding de la requête
        query_embedding = self.model.encode([query], convert_to_numpy=True)[0]
        
        # Recherche
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=filter_metadata
        )
        
        return results
    
    def search_by_language(self, query: str, language: str = 'mixed', n_results: int = 5):
        """
        Recherche spécifique par langue dans les chartes/cartulaires
        
        Args:
            query: Recherche
            language: 'latin', 'french', 'mixed'
            n_results: Nombre de résultats
        """
        if language == 'mixed':
            filter_meta = {"is_mixed": True}
        else:
            filter_meta = {"dominant_lang": language}
        
        return self.search(query, n_results, filter_meta)
    
    def search_in_cartulary(self, query: str, institution: str = None, 
                           act_number: str = None, n_results: int = 5):
        """
        Recherche spécifique dans les cartulaires
        
        Args:
            query: Recherche
            institution: Nom de l'institution (ex: 'saint-denis', 'cluny')
            act_number: Numéro d'acte spécifique
            n_results: Nombre de résultats
        """
        filter_meta = {"is_cartulary": True}
        
        if institution:
            filter_meta["institution"] = institution
        
        if act_number:
            filter_meta["act_number"] = str(act_number)
        
        return self.search(query, n_results, filter_meta)
    
    def display_results(self, results, max_chars: int = 300):
        """Affiche les résultats de recherche de manière lisible"""
        print("\n" + "="*80)
        print("🔍 RÉSULTATS DE RECHERCHE")
        print("="*80 + "\n")
        
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ), 1):
            # En-tête du résultat
            print(f"[{i}] 📄 {metadata['filename']} (chunk {metadata['chunk_id']}/{metadata['total_chunks']})")
            print(f"    📊 Similarité: {1 - distance:.3f}")
            
            # Type de document
            doc_type = []
            if metadata.get('is_cartulary'):
                doc_type.append("📚 Cartulaire")
                if metadata.get('institution'):
                    doc_type.append(f"({metadata['institution']})")
                if metadata.get('act_number'):
                    doc_type.append(f"Acte n°{metadata['act_number']}")
            elif metadata.get('is_charter'):
                doc_type.append("📜 Charte")
            elif metadata.get('is_academic'):
                doc_type.append("📖 Document académique")
            
            if doc_type:
                print(f"    {' '.join(doc_type)}")
            
            # Notes de bas de page (documents académiques)
            if metadata.get('has_footnotes'):
                note_count = metadata.get('footnote_count', 0)
                note_nums = metadata.get('footnote_numbers', '')
                print(f"    📝 Contient {note_count} note(s): [{note_nums}]")
            
            # Informations linguistiques
            if metadata.get('is_charter') or metadata.get('is_cartulary'):
                lang_info = []
                if metadata.get('dominant_lang'):
                    lang_icon = "🇻🇦" if metadata['dominant_lang'] == 'latin' else "🇫🇷"
                    lang_info.append(f"{lang_icon} {metadata['dominant_lang'].capitalize()}")
                if metadata.get('is_mixed'):
                    lang_info.append("(mixte)")
                if metadata.get('latin_ratio') is not None:
                    lang_info.append(f"Latin: {metadata['latin_ratio']*100:.0f}%")
                if metadata.get('french_ratio') is not None:
                    lang_info.append(f"FR: {metadata['french_ratio']*100:.0f}%")
                
                if lang_info:
                    print(f"    {' '.join(lang_info)}")
            
            # Contenu
            print(f"    💬 {doc[:max_chars]}{'...' if len(doc) > max_chars else ''}")
            print()


# ============================================================================
# EXEMPLE D'UTILISATION
# ============================================================================

if __name__ == "__main__":
    
    # 1. INITIALISATION
    # Modèles recommandés selon vos besoins:
    # - 'intfloat/multilingual-e5-large' : meilleur qualité (1024 dim)
    # - 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2' : équilibré (768 dim)
    # - 'dangvantuan/sentence-camembert-large' : spécialisé français (768 dim)
    
    vectorizer = HistoricalDocVectorizer(
        db_path="./vector_db_historique",
        model_name='intfloat/multilingual-e5-large'
    )
    
    # 2. VECTORISATION
    # Remplacez par le chemin de vos documents
    vectorizer.process_directory(
        directory_path="./mes_documents_historiques",
        extensions=['.pdf', '.txt', '.md']
    )
    
    # 3. RECHERCHE SÉMANTIQUE
    print("\n🔍 Test de recherche...")
    
    # Recherche générale
    query = "donations de terres dans les cartulaires médiévaux"
    results = vectorizer.search(query, n_results=5)
    vectorizer.display_results(results)
    
    # 4. RECHERCHE SPÉCIFIQUE DANS LES CHARTES
    print("\n🔍 Recherche dans les chartes en latin...")
    results_latin = vectorizer.search_by_language(
        query="donatio terrae ecclesiae",
        language='latin',
        n_results=3
    )
    vectorizer.display_results(results_latin)
    
    # 5. RECHERCHE DANS LES CARTULAIRES
    print("\n📚 Recherche dans les cartulaires...")
    results_cart = vectorizer.search(
        query="privilegium monasterium abbas",
        n_results=5,
        filter_metadata={"is_cartulary": True}
    )
    vectorizer.display_results(results_cart)
    
    # Recherche dans un cartulaire spécifique
    print("\n📚 Recherche dans le cartulaire de Saint-Denis...")
    results_sd = vectorizer.search_in_cartulary(
        query="donatio rex Francia",
        institution="saint-denis",
        n_results=3
    )
    vectorizer.display_results(results_sd)
    
    # 6. RECHERCHE AVEC FILTRES AVANCÉS
    # Uniquement les chartes (exclut cartulaires et articles)
    # results_charters_only = vectorizer.search(
    #     query="seigneur abbaye",
    #     n_results=5,
    #     filter_metadata={"is_charter": True, "is_cartulary": False}
    # )
    
    print("✅ Vectorisation terminée ! La base est prête à l'emploi.")
, line):
                continue
            
            # Ignorer les lignes avec juste titre + numéro de page
            if re.match(r'^.{5,80}\s+\d{1,4}\s*
        """
        Extrait et intègre les notes de bas de page au texte
        
        Returns:
            (texte_enrichi, métadonnées_notes)
        """
        # Détecter section des notes
        notes_markers = [
            r'\n\s*(?:NOTES?|Notes de bas de page|Footnotes?|References)\s*\n',
        ]
        
        notes_section_start = None
        for marker in notes_markers:
            match = re.search(marker, text, re.IGNORECASE)
            if match:
                notes_section_start = match.end()
                break
        
        if not notes_section_start:
            # Pas de notes détectées
            return text, {'has_footnotes': False, 'count': 0}
        
        # Séparer texte principal et notes
        main_text = text[:notes_section_start]
        notes_section = text[notes_section_start:]
        
        # Extraire les notes individuelles
        # Pattern: numéro. texte (jusqu'au prochain numéro)
        footnotes = {}
        note_pattern = r'^(\d+)\.\s+(.+?)(?=^\d+\.|$)'
        matches = re.finditer(note_pattern, notes_section, re.MULTILINE | re.DOTALL)
        
        for match in matches:
            num = match.group(1)
            content = match.group(2).strip()
            # Limiter la longueur pour ne pas surcharger
            if len(content) > 300:
                content = content[:300] + "..."
            footnotes[num] = content
        
        if not footnotes:
            return text, {'has_footnotes': False, 'count': 0}
        
        # Intégrer les notes dans le texte principal
        # Remplacer [N] par [N: contenu]
        enriched_text = main_text
        for num, content in footnotes.items():
            # Pattern flexible pour les renvois
            patterns = [
                rf'\[{num}\]',
                rf'\({num}\)',
                rf'(?<!\d){num}(?!\d)'  # Numéro isolé (avec précaution)
            ]
            
            replacement = f"[Note {num}: {content}]"
            
            for pattern in patterns[:1]:  # Utiliser surtout [N]
                enriched_text = re.sub(pattern, replacement, enriched_text, count=1)
        
        return enriched_text, {
            'has_footnotes': True,
            'count': len(footnotes),
            'numbers': list(footnotes.keys())
        }
    
    def detect_charter_language(self, text: str) -> Dict[str, float]:
        """
        Détecte la proportion de latin vs français dans un texte
        Utile pour les chartes médiévales mixtes
        """
        # Mots latins courants dans les chartes
        latin_markers = {
            'ego', 'nos', 'dei', 'gratia', 'rex', 'ecclesia', 'deus',
            'dominus', 'sanctus', 'anno', 'et', 'in', 'ad', 'de', 'pro',
            'cum', 'quod', 'qui', 'quae', 'hoc', 'est', 'sit', 'sunt',
            'fuit', 'habeo', 'facio', 'dico', 'volo', 'omnis', 'totus',
            'carta', 'notum', 'presentibus', 'testibus', 'sigillum',
            'donatio', 'concessio', 'perpetuum', 'hereditarius'
        }
        
        # Mots français anciens courants
        french_markers = {
            'le', 'la', 'les', 'de', 'des', 'du', 'un', 'une',
            'et', 'en', 'pour', 'par', 'avec', 'tous', 'tout',
            'nous', 'je', 'vous', 'qui', 'que', 'dont', 'est', 'sont',
            'fut', 'faire', 'dire', 'avoir', 'donner', 'tenir',
            'seigneur', 'dame', 'comte', 'roi', 'eglise', 'charte',
            'donne', 'octroi', 'confirme', 'presente', 'tesmoing'
        }
        
        words = text.lower().split()
        total = len(words)
        
        if total == 0:
            return {'latin': 0.0, 'french': 0.0, 'mixed': True}
        
        latin_count = sum(1 for w in words if w in latin_markers)
        french_count = sum(1 for w in words if w in french_markers)
        
        latin_ratio = latin_count / total
        french_ratio = french_count / total
        
        # Considéré comme mixte si les deux langues > 10%
        is_mixed = latin_ratio > 0.1 and french_ratio > 0.1
        
        return {
            'latin': latin_ratio,
            'french': french_ratio,
            'mixed': is_mixed,
            'dominant': 'latin' if latin_ratio > french_ratio else 'french'
        }
    
    def preprocess_charter(self, text: str) -> str:
        """
        Prétraitement spécifique pour chartes médiévales
        - Normalisation caractères anciens
        - Expansion abréviations courantes
        """
        # Caractères anciens → modernes
        char_replacements = {
            'ſ': 's',  # s long
            'æ': 'ae',
            'œ': 'oe',
            'ẽ': 'em',
            'ã': 'an',
            'õ': 'on',
            'ꝰ': 'us',
            'ꝑ': 'per',
            'ꝓ': 'pro',
            'ꝙ': 'que',
            '&': 'et'
        }
        
        for old, new in char_replacements.items():
            text = text.replace(old, new)
        
        # Abréviations latines courantes
        abbreviations = {
            'xp̄i': 'christi',
            'xp̄o': 'christo',
            'dñs': 'dominus',
            'dñi': 'domini',
            'dño': 'domino',
            'ecc̄a': 'ecclesia',
            'sc̄s': 'sanctus',
            'sc̄i': 'sancti',
            'sc̄o': 'sancto'
        }
        
        for abbr, full in abbreviations.items():
            text = text.replace(abbr, full)
        
        return text
    
    def preprocess_cartulary(self, text: str) -> Tuple[str, List[Dict]]:
        """
        Prétraitement pour cartulaires avec extraction de métadonnées éditoriales
        Returns: (texte nettoyé, liste des actes détectés avec numéros)
        """
        # 1. Normalisation de base
        text = self.preprocess_charter(text)
        
        # 2. Détection des numéros d'actes
        # Patterns courants: [123], (123), N° 123, Acte 123, etc.
        act_patterns = [
            r'\[(\d+)\]',           # [123]
            r'\((\d+)\)',           # (123)
            r'N°\s*(\d+)',          # N° 123
            r'Acte\s+(\d+)',        # Acte 123
            r'Charte\s+(\d+)',      # Charte 123
            r'^(\d+)\.',            # Début de ligne: 123.
            r'^\s*(\d+)\s*\n',      # Numéro seul sur une ligne
        ]
        
        acts_found = []
        for pattern in act_patterns:
            matches = re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE)
            for match in matches:
                act_num = match.group(1)
                position = match.start()
                acts_found.append({
                    'number': act_num,
                    'position': position,
                    'pattern': pattern
                })
        
        # Trier par position
        acts_found.sort(key=lambda x: x['position'])
        
        # 3. Identification des notes éditoriales à supprimer
        # Entre crochets [], entre parenthèses avec mots clés éditoriaux
        editorial_patterns = [
            r'\[(?:fol|f)\.\s*\d+[rv]?\]',  # [fol. 123r]
            r'\[(?:sic|!)\]',                # [sic] [!]
            r'\((?:éd|ed)\.\s+[^\)]+\)',    # (éd. Dupont)
            r'\[\.{3}\]',                    # [...] lacune
        ]
        
        cleaned_text = text
        for pattern in editorial_patterns:
            cleaned_text = re.sub(pattern, '', cleaned_text)
        
        return cleaned_text, acts_found
    
    def detect_cartulary_metadata(self, text: str, filename: str) -> Dict:
        """
        Extrait les métadonnées spécifiques d'un cartulaire
        """
        metadata = {
            'is_cartulary': True,
            'total_acts_estimated': 0,
            'date_range': [],
            'institution': None
        }
        
        # Détecter l'institution dans le nom du fichier ou le texte
        institutions_keywords = {
            'saint-denis': ['saint-denis', 'sancti dionysii', 's. denis'],
            'cluny': ['cluny', 'cluniacensis', 'cluniacense'],
            'chartres': ['chartres', 'carnotensis'],
            'reims': ['reims', 'remensis'],
            'notre-dame': ['notre-dame', 'beate marie']
        }
        
        filename_lower = filename.lower()
        text_sample = text[:2000].lower()  # Premier échantillon
        
        for institution, keywords in institutions_keywords.items():
            if any(kw in filename_lower or kw in text_sample for kw in keywords):
                metadata['institution'] = institution
                break
        
        # Estimation du nombre d'actes (patterns de numérotation)
        act_numbers = re.findall(r'(?:\[|N°\s*|Acte\s+)(\d+)', text[:10000])
        if act_numbers:
            metadata['total_acts_estimated'] = max([int(n) for n in act_numbers])
        
        # Détection de plage de dates (si mentionné en intro)
        intro_dates = re.findall(r'(\d{3,4})\s*[-–]\s*(\d{3,4})', text[:5000])
        if intro_dates:
            metadata['date_range'] = [intro_dates[0][0], intro_dates[0][1]]
        
        return metadata
        """
        Lit un fichier texte avec détection d'encodage
        """
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        for encoding in encodings:
            try:
                return txt_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        print(f"❌ Impossible de décoder {txt_path.name}")
        self.stats['failed_files'].append(str(txt_path))
        return ""
    
    def process_document(self, file_path: Path) -> int:
        """
        Traite un document individuel avec support des notes de bas de page
        Returns: nombre de chunks créés
        """
        # Extraction du texte
        if file_path.suffix.lower() == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_path.suffix.lower() in ['.txt', '.md']:
            text = self.extract_text_from_txt(file_path)
        else:
            print(f"⏭️  Format non supporté: {file_path.suffix}")
            return 0
        
        if not text or len(text) < 100:
            print(f"⚠️  Document vide ou trop court: {file_path.name}")
            return 0
        
        # Détection du type de document
        is_cartulary = 'cartulaire' in file_path.parts or 'cartulary' in file_path.parts
        is_charter = 'charte' in file_path.parts or (not is_cartulary and 'charter' in file_path.parts)
        is_academic = not (is_charter or is_cartulary)  # Articles, thèses
        
        # Gestion des notes de bas de page pour documents académiques
        footnote_metadata = {'has_footnotes': False, 'count': 0}
        if is_academic and self.process_footnotes:
            text, footnote_metadata = self.extract_and_integrate_footnotes(text)
        
        # Prétraitement et sélection du splitter
        cartulary_metadata = None
        acts_info = None
        
        if is_cartulary:
            text, acts_info = self.preprocess_cartulary(text)
            cartulary_metadata = self.detect_cartulary_metadata(text, file_path.name)
            lang_info = self.detect_charter_language(text[:5000])  # Échantillon
            splitter = self.cartulary_splitter
        elif is_charter:
            text = self.preprocess_charter(text)
            lang_info = self.detect_charter_language(text)
            splitter = self.charter_splitter
        else:
            lang_info = None
            splitter = self.splitter
        
        # Découpage en chunks
        chunks = splitter.split_text(text)
        
        if not chunks:
            return 0
        
        # Génération des embeddings (GPU accéléré)
        embeddings = self.model.encode(
            chunks,
            batch_size=32,  # Optimisé pour 8GB VRAM
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        # Préparation des métadonnées enrichies
        ids = [f"{file_path.stem}_{i}_{hash(chunk)%10000}" for i, chunk in enumerate(chunks)]
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            metadata = {
                "source": str(file_path),
                "filename": file_path.name,
                "chunk_id": i,
                "total_chunks": len(chunks),
                "file_type": file_path.suffix[1:],
                "is_charter": is_charter,
                "is_cartulary": is_cartulary,
                "is_academic": is_academic
            }
            
            # Métadonnées des notes (pour documents académiques)
            if is_academic and footnote_metadata['has_footnotes']:
                # Compter les notes présentes dans ce chunk
                chunk_notes = re.findall(r'\[Note (\d+):', chunk)
                metadata.update({
                    'has_footnotes': len(chunk_notes) > 0,
                    'footnote_count': len(chunk_notes),
                    'footnote_numbers': ','.join(chunk_notes) if chunk_notes else None
                })
            
            # Métadonnées linguistiques pour chartes et cartulaires
            if (is_charter or is_cartulary) and lang_info:
                metadata.update({
                    "latin_ratio": round(lang_info['latin'], 3),
                    "french_ratio": round(lang_info['french'], 3),
                    "is_mixed": lang_info['mixed'],
                    "dominant_lang": lang_info['dominant']
                })
            
            # Métadonnées spécifiques aux cartulaires
            if is_cartulary and cartulary_metadata:
                metadata.update({
                    "institution": cartulary_metadata.get('institution'),
                    "estimated_total_acts": cartulary_metadata.get('total_acts_estimated'),
                    "date_range": str(cartulary_metadata.get('date_range', [])) if cartulary_metadata.get('date_range') else None
                })
                
                # Tenter d'identifier le numéro d'acte pour ce chunk
                if acts_info:
                    chunk_start_pos = sum(len(c) for c in chunks[:i])
                    # Trouver l'acte le plus proche avant ce chunk
                    relevant_acts = [a for a in acts_info if a['position'] <= chunk_start_pos]
                    if relevant_acts:
                        current_act = relevant_acts[-1]
                        metadata['act_number'] = current_act['number']
            
            metadatas.append(metadata)
        
        # Ajout à la base vectorielle
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )
        
        return len(chunks)
    
    def process_directory(self, directory_path: str, extensions: List[str] = None):
        """
        Traite tous les documents d'un répertoire et ses sous-répertoires
        
        Args:
            directory_path: Chemin du répertoire contenant les documents
            extensions: Liste d'extensions à traiter (défaut: .pdf, .txt, .md)
        """
        if extensions is None:
            extensions = ['.pdf', '.txt', '.md']
        
        directory = Path(directory_path)
        if not directory.exists():
            raise ValueError(f"Le répertoire {directory_path} n'existe pas")
        
        # Collecte des fichiers
        files = []
        for ext in extensions:
            files.extend(directory.rglob(f"*{ext}"))
        
        print(f"\n📚 {len(files)} fichiers trouvés")
        print(f"📂 Extensions: {', '.join(extensions)}")
        print(f"🔧 Device: {self.device.upper()}\n")
        
        # Traitement avec barre de progression
        for file_path in tqdm(files, desc="Vectorisation", unit="fichier"):
            chunks_count = self.process_document(file_path)
            
            if chunks_count > 0:
                self.stats['files_processed'] += 1
                self.stats['total_chunks'] += chunks_count
                tqdm.write(f"✓ {file_path.name}: {chunks_count} chunks")
        
        # Affichage des statistiques finales
        self._print_stats()
    
    def _print_stats(self):
        """Affiche les statistiques de traitement"""
        print("\n" + "="*60)
        print("📊 STATISTIQUES DE VECTORISATION")
        print("="*60)
        print(f"✅ Fichiers traités: {self.stats['files_processed']}")
        print(f"📝 Total de chunks: {self.stats['total_chunks']}")
        print(f"📍 Vecteurs dans la DB: {self.collection.count()}")
        
        if self.stats['failed_files']:
            print(f"\n❌ Fichiers échoués ({len(self.stats['failed_files'])}):")
            for f in self.stats['failed_files'][:5]:
                print(f"   - {f}")
            if len(self.stats['failed_files']) > 5:
                print(f"   ... et {len(self.stats['failed_files'])-5} autres")
        print("="*60 + "\n")
    
    def search(self, query: str, n_results: int = 5, filter_metadata: Dict = None):
        """
        Recherche sémantique dans le corpus
        
        Args:
            query: Question ou recherche
            n_results: Nombre de résultats
            filter_metadata: Filtres sur les métadonnées 
                Ex: {"is_charter": True}
                Ex: {"is_cartulary": True}
                Ex: {"institution": "saint-denis"}
                Ex: {"dominant_lang": "latin"}
                Ex: {"file_type": "pdf"}
        """
        # Génération de l'embedding de la requête
        query_embedding = self.model.encode([query], convert_to_numpy=True)[0]
        
        # Recherche
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=filter_metadata
        )
        
        return results
    
    def search_by_language(self, query: str, language: str = 'mixed', n_results: int = 5):
        """
        Recherche spécifique par langue dans les chartes/cartulaires
        
        Args:
            query: Recherche
            language: 'latin', 'french', 'mixed'
            n_results: Nombre de résultats
        """
        if language == 'mixed':
            filter_meta = {"is_mixed": True}
        else:
            filter_meta = {"dominant_lang": language}
        
        return self.search(query, n_results, filter_meta)
    
    def search_in_cartulary(self, query: str, institution: str = None, 
                           act_number: str = None, n_results: int = 5):
        """
        Recherche spécifique dans les cartulaires
        
        Args:
            query: Recherche
            institution: Nom de l'institution (ex: 'saint-denis', 'cluny')
            act_number: Numéro d'acte spécifique
            n_results: Nombre de résultats
        """
        filter_meta = {"is_cartulary": True}
        
        if institution:
            filter_meta["institution"] = institution
        
        if act_number:
            filter_meta["act_number"] = str(act_number)
        
        return self.search(query, n_results, filter_meta)
    
    def display_results(self, results, max_chars: int = 300):
        """Affiche les résultats de recherche de manière lisible"""
        print("\n" + "="*80)
        print("🔍 RÉSULTATS DE RECHERCHE")
        print("="*80 + "\n")
        
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ), 1):
            # En-tête du résultat
            print(f"[{i}] 📄 {metadata['filename']} (chunk {metadata['chunk_id']}/{metadata['total_chunks']})")
            print(f"    📊 Similarité: {1 - distance:.3f}")
            
            # Type de document
            doc_type = []
            if metadata.get('is_cartulary'):
                doc_type.append("📚 Cartulaire")
                if metadata.get('institution'):
                    doc_type.append(f"({metadata['institution']})")
                if metadata.get('act_number'):
                    doc_type.append(f"Acte n°{metadata['act_number']}")
            elif metadata.get('is_charter'):
                doc_type.append("📜 Charte")
            elif metadata.get('is_academic'):
                doc_type.append("📖 Document académique")
            
            if doc_type:
                print(f"    {' '.join(doc_type)}")
            
            # Notes de bas de page (documents académiques)
            if metadata.get('has_footnotes'):
                note_count = metadata.get('footnote_count', 0)
                note_nums = metadata.get('footnote_numbers', '')
                print(f"    📝 Contient {note_count} note(s): [{note_nums}]")
            
            # Informations linguistiques
            if metadata.get('is_charter') or metadata.get('is_cartulary'):
                lang_info = []
                if metadata.get('dominant_lang'):
                    lang_icon = "🇻🇦" if metadata['dominant_lang'] == 'latin' else "🇫🇷"
                    lang_info.append(f"{lang_icon} {metadata['dominant_lang'].capitalize()}")
                if metadata.get('is_mixed'):
                    lang_info.append("(mixte)")
                if metadata.get('latin_ratio') is not None:
                    lang_info.append(f"Latin: {metadata['latin_ratio']*100:.0f}%")
                if metadata.get('french_ratio') is not None:
                    lang_info.append(f"FR: {metadata['french_ratio']*100:.0f}%")
                
                if lang_info:
                    print(f"    {' '.join(lang_info)}")
            
            # Contenu
            print(f"    💬 {doc[:max_chars]}{'...' if len(doc) > max_chars else ''}")
            print()


# ============================================================================
# EXEMPLE D'UTILISATION
# ============================================================================

if __name__ == "__main__":
    
    # 1. INITIALISATION
    # Modèles recommandés selon vos besoins:
    # - 'intfloat/multilingual-e5-large' : meilleur qualité (1024 dim)
    # - 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2' : équilibré (768 dim)
    # - 'dangvantuan/sentence-camembert-large' : spécialisé français (768 dim)
    
    vectorizer = HistoricalDocVectorizer(
        db_path="./vector_db_historique",
        model_name='intfloat/multilingual-e5-large'
    )
    
    # 2. VECTORISATION
    # Remplacez par le chemin de vos documents
    vectorizer.process_directory(
        directory_path="./mes_documents_historiques",
        extensions=['.pdf', '.txt', '.md']
    )
    
    # 3. RECHERCHE SÉMANTIQUE
    print("\n🔍 Test de recherche...")
    
    # Recherche générale
    query = "donations de terres dans les cartulaires médiévaux"
    results = vectorizer.search(query, n_results=5)
    vectorizer.display_results(results)
    
    # 4. RECHERCHE SPÉCIFIQUE DANS LES CHARTES
    print("\n🔍 Recherche dans les chartes en latin...")
    results_latin = vectorizer.search_by_language(
        query="donatio terrae ecclesiae",
        language='latin',
        n_results=3
    )
    vectorizer.display_results(results_latin)
    
    # 5. RECHERCHE DANS LES CARTULAIRES
    print("\n📚 Recherche dans les cartulaires...")
    results_cart = vectorizer.search(
        query="privilegium monasterium abbas",
        n_results=5,
        filter_metadata={"is_cartulary": True}
    )
    vectorizer.display_results(results_cart)
    
    # Recherche dans un cartulaire spécifique
    print("\n📚 Recherche dans le cartulaire de Saint-Denis...")
    results_sd = vectorizer.search_in_cartulary(
        query="donatio rex Francia",
        institution="saint-denis",
        n_results=3
    )
    vectorizer.display_results(results_sd)
    
    # 6. RECHERCHE AVEC FILTRES AVANCÉS
    # Uniquement les chartes (exclut cartulaires et articles)
    # results_charters_only = vectorizer.search(
    #     query="seigneur abbaye",
    #     n_results=5,
    #     filter_metadata={"is_charter": True, "is_cartulary": False}
    # )
    
    print("✅ Vectorisation terminée ! La base est prête à l'emploi.")
, line):
                continue
            
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _remove_table_of_contents(self, text: str) -> str:
        """Supprime la table des matières"""
        toc_markers = [
            r'\n\s*(?:TABLE DES MATIÈRES|SOMMAIRE|TABLE OF CONTENTS|CONTENTS)\s*\n',
        ]
        
        for marker in toc_markers:
            match = re.search(marker, text, re.IGNORECASE)
            if match:
                toc_start = match.start()
                
                # Chercher la fin (introduction, chapitre 1)
                end_markers = [
                    r'\n\s*(?:INTRODUCTION|CHAPITRE|CHAPTER)\s+\d*\s*\n',
                ]
                
                for end_marker in end_markers:
                    end_match = re.search(end_marker, text[toc_start:], re.IGNORECASE)
                    if end_match:
                        toc_end = toc_start + end_match.start()
                        text = text[:toc_start] + text[toc_end:]
                        break
                
                break
        
        return text
    
    def _fix_ocr_errors(self, text: str) -> str:
        """Corrige les erreurs OCR courantes"""
        # Ligatures
        text = text.replace('ﬁ', 'fi')
        text = text.replace('ﬂ', 'fl')
        text = text.replace('ﬀ', 'ff')
        text = text.replace('ﬃ', 'ffi')
        text = text.replace('ﬄ', 'ffl')
        
        # Tirets de coupure
        text = text.replace('¬', '')
        text = text.replace('­', '')
        
        # Corrections contextuelles
        # "rn" → "m" dans certains contextes
        text = re.sub(r'\brn([aeiouéèêàâôûîïy])', r'm\1', text, flags=re.IGNORECASE)
        
        # "0" → "O" dans les noms propres
        text = re.sub(r'\b0([a-z])', r'O\1', text)
        
        # Espaces avant ponctuation (erreur OCR française)
        text = re.sub(r'\s+([,;:!?])', r'\1', text)
        
        # Tirets de coupure en fin de ligne
        text = re.sub(r'-\s*\n\s*', '', text)
        
        # Guillemets mal formés
        text = text.replace(',,', '«').replace("''", '»')
        
        # Caractères de contrôle
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        return text
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalise les espaces et sauts de ligne"""
        # Supprimer espaces en fin de ligne
        text = re.sub(r' +\n', '\n', text)
        
        # Supprimer lignes vides multiples (max 2)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Normaliser les espaces multiples
        text = re.sub(r'  +', ' ', text)
        
        return text.strip()
    
    def extract_and_integrate_footnotes(self, text: str) -> Tuple[str, Dict]:
        """
        Extrait et intègre les notes de bas de page au texte
        
        Returns:
            (texte_enrichi, métadonnées_notes)
        """
        # Détecter section des notes
        notes_markers = [
            r'\n\s*(?:NOTES?|Notes de bas de page|Footnotes?|References)\s*\n',
        ]
        
        notes_section_start = None
        for marker in notes_markers:
            match = re.search(marker, text, re.IGNORECASE)
            if match:
                notes_section_start = match.end()
                break
        
        if not notes_section_start:
            # Pas de notes détectées
            return text, {'has_footnotes': False, 'count': 0}
        
        # Séparer texte principal et notes
        main_text = text[:notes_section_start]
        notes_section = text[notes_section_start:]
        
        # Extraire les notes individuelles
        # Pattern: numéro. texte (jusqu'au prochain numéro)
        footnotes = {}
        note_pattern = r'^(\d+)\.\s+(.+?)(?=^\d+\.|$)'
        matches = re.finditer(note_pattern, notes_section, re.MULTILINE | re.DOTALL)
        
        for match in matches:
            num = match.group(1)
            content = match.group(2).strip()
            # Limiter la longueur pour ne pas surcharger
            if len(content) > 300:
                content = content[:300] + "..."
            footnotes[num] = content
        
        if not footnotes:
            return text, {'has_footnotes': False, 'count': 0}
        
        # Intégrer les notes dans le texte principal
        # Remplacer [N] par [N: contenu]
        enriched_text = main_text
        for num, content in footnotes.items():
            # Pattern flexible pour les renvois
            patterns = [
                rf'\[{num}\]',
                rf'\({num}\)',
                rf'(?<!\d){num}(?!\d)'  # Numéro isolé (avec précaution)
            ]
            
            replacement = f"[Note {num}: {content}]"
            
            for pattern in patterns[:1]:  # Utiliser surtout [N]
                enriched_text = re.sub(pattern, replacement, enriched_text, count=1)
        
        return enriched_text, {
            'has_footnotes': True,
            'count': len(footnotes),
            'numbers': list(footnotes.keys())
        }
    
    def detect_charter_language(self, text: str) -> Dict[str, float]:
        """
        Détecte la proportion de latin vs français dans un texte
        Utile pour les chartes médiévales mixtes
        """
        # Mots latins courants dans les chartes
        latin_markers = {
            'ego', 'nos', 'dei', 'gratia', 'rex', 'ecclesia', 'deus',
            'dominus', 'sanctus', 'anno', 'et', 'in', 'ad', 'de', 'pro',
            'cum', 'quod', 'qui', 'quae', 'hoc', 'est', 'sit', 'sunt',
            'fuit', 'habeo', 'facio', 'dico', 'volo', 'omnis', 'totus',
            'carta', 'notum', 'presentibus', 'testibus', 'sigillum',
            'donatio', 'concessio', 'perpetuum', 'hereditarius'
        }
        
        # Mots français anciens courants
        french_markers = {
            'le', 'la', 'les', 'de', 'des', 'du', 'un', 'une',
            'et', 'en', 'pour', 'par', 'avec', 'tous', 'tout',
            'nous', 'je', 'vous', 'qui', 'que', 'dont', 'est', 'sont',
            'fut', 'faire', 'dire', 'avoir', 'donner', 'tenir',
            'seigneur', 'dame', 'comte', 'roi', 'eglise', 'charte',
            'donne', 'octroi', 'confirme', 'presente', 'tesmoing'
        }
        
        words = text.lower().split()
        total = len(words)
        
        if total == 0:
            return {'latin': 0.0, 'french': 0.0, 'mixed': True}
        
        latin_count = sum(1 for w in words if w in latin_markers)
        french_count = sum(1 for w in words if w in french_markers)
        
        latin_ratio = latin_count / total
        french_ratio = french_count / total
        
        # Considéré comme mixte si les deux langues > 10%
        is_mixed = latin_ratio > 0.1 and french_ratio > 0.1
        
        return {
            'latin': latin_ratio,
            'french': french_ratio,
            'mixed': is_mixed,
            'dominant': 'latin' if latin_ratio > french_ratio else 'french'
        }
    
    def preprocess_charter(self, text: str) -> str:
        """
        Prétraitement spécifique pour chartes médiévales
        - Normalisation caractères anciens
        - Expansion abréviations courantes
        """
        # Caractères anciens → modernes
        char_replacements = {
            'ſ': 's',  # s long
            'æ': 'ae',
            'œ': 'oe',
            'ẽ': 'em',
            'ã': 'an',
            'õ': 'on',
            'ꝰ': 'us',
            'ꝑ': 'per',
            'ꝓ': 'pro',
            'ꝙ': 'que',
            '&': 'et'
        }
        
        for old, new in char_replacements.items():
            text = text.replace(old, new)
        
        # Abréviations latines courantes
        abbreviations = {
            'xp̄i': 'christi',
            'xp̄o': 'christo',
            'dñs': 'dominus',
            'dñi': 'domini',
            'dño': 'domino',
            'ecc̄a': 'ecclesia',
            'sc̄s': 'sanctus',
            'sc̄i': 'sancti',
            'sc̄o': 'sancto'
        }
        
        for abbr, full in abbreviations.items():
            text = text.replace(abbr, full)
        
        return text
    
    def preprocess_cartulary(self, text: str) -> Tuple[str, List[Dict]]:
        """
        Prétraitement pour cartulaires avec extraction de métadonnées éditoriales
        Returns: (texte nettoyé, liste des actes détectés avec numéros)
        """
        # 1. Normalisation de base
        text = self.preprocess_charter(text)
        
        # 2. Détection des numéros d'actes
        # Patterns courants: [123], (123), N° 123, Acte 123, etc.
        act_patterns = [
            r'\[(\d+)\]',           # [123]
            r'\((\d+)\)',           # (123)
            r'N°\s*(\d+)',          # N° 123
            r'Acte\s+(\d+)',        # Acte 123
            r'Charte\s+(\d+)',      # Charte 123
            r'^(\d+)\.',            # Début de ligne: 123.
            r'^\s*(\d+)\s*\n',      # Numéro seul sur une ligne
        ]
        
        acts_found = []
        for pattern in act_patterns:
            matches = re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE)
            for match in matches:
                act_num = match.group(1)
                position = match.start()
                acts_found.append({
                    'number': act_num,
                    'position': position,
                    'pattern': pattern
                })
        
        # Trier par position
        acts_found.sort(key=lambda x: x['position'])
        
        # 3. Identification des notes éditoriales à supprimer
        # Entre crochets [], entre parenthèses avec mots clés éditoriaux
        editorial_patterns = [
            r'\[(?:fol|f)\.\s*\d+[rv]?\]',  # [fol. 123r]
            r'\[(?:sic|!)\]',                # [sic] [!]
            r'\((?:éd|ed)\.\s+[^\)]+\)',    # (éd. Dupont)
            r'\[\.{3}\]',                    # [...] lacune
        ]
        
        cleaned_text = text
        for pattern in editorial_patterns:
            cleaned_text = re.sub(pattern, '', cleaned_text)
        
        return cleaned_text, acts_found
    
    def detect_cartulary_metadata(self, text: str, filename: str) -> Dict:
        """
        Extrait les métadonnées spécifiques d'un cartulaire
        """
        metadata = {
            'is_cartulary': True,
            'total_acts_estimated': 0,
            'date_range': [],
            'institution': None
        }
        
        # Détecter l'institution dans le nom du fichier ou le texte
        institutions_keywords = {
            'saint-denis': ['saint-denis', 'sancti dionysii', 's. denis'],
            'cluny': ['cluny', 'cluniacensis', 'cluniacense'],
            'chartres': ['chartres', 'carnotensis'],
            'reims': ['reims', 'remensis'],
            'notre-dame': ['notre-dame', 'beate marie']
        }
        
        filename_lower = filename.lower()
        text_sample = text[:2000].lower()  # Premier échantillon
        
        for institution, keywords in institutions_keywords.items():
            if any(kw in filename_lower or kw in text_sample for kw in keywords):
                metadata['institution'] = institution
                break
        
        # Estimation du nombre d'actes (patterns de numérotation)
        act_numbers = re.findall(r'(?:\[|N°\s*|Acte\s+)(\d+)', text[:10000])
        if act_numbers:
            metadata['total_acts_estimated'] = max([int(n) for n in act_numbers])
        
        # Détection de plage de dates (si mentionné en intro)
        intro_dates = re.findall(r'(\d{3,4})\s*[-–]\s*(\d{3,4})', text[:5000])
        if intro_dates:
            metadata['date_range'] = [intro_dates[0][0], intro_dates[0][1]]
        
        return metadata
        """
        Lit un fichier texte avec détection d'encodage
        """
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        for encoding in encodings:
            try:
                return txt_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        print(f"❌ Impossible de décoder {txt_path.name}")
        self.stats['failed_files'].append(str(txt_path))
        return ""
    
    def process_document(self, file_path: Path) -> int:
        """
        Traite un document individuel avec support des notes de bas de page
        Returns: nombre de chunks créés
        """
        # Extraction du texte
        if file_path.suffix.lower() == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_path.suffix.lower() in ['.txt', '.md']:
            text = self.extract_text_from_txt(file_path)
        else:
            print(f"⏭️  Format non supporté: {file_path.suffix}")
            return 0
        
        if not text or len(text) < 100:
            print(f"⚠️  Document vide ou trop court: {file_path.name}")
            return 0
        
        # Détection du type de document
        is_cartulary = 'cartulaire' in file_path.parts or 'cartulary' in file_path.parts
        is_charter = 'charte' in file_path.parts or (not is_cartulary and 'charter' in file_path.parts)
        is_academic = not (is_charter or is_cartulary)  # Articles, thèses
        
        # Gestion des notes de bas de page pour documents académiques
        footnote_metadata = {'has_footnotes': False, 'count': 0}
        if is_academic and self.process_footnotes:
            text, footnote_metadata = self.extract_and_integrate_footnotes(text)
        
        # Prétraitement et sélection du splitter
        cartulary_metadata = None
        acts_info = None
        
        if is_cartulary:
            text, acts_info = self.preprocess_cartulary(text)
            cartulary_metadata = self.detect_cartulary_metadata(text, file_path.name)
            lang_info = self.detect_charter_language(text[:5000])  # Échantillon
            splitter = self.cartulary_splitter
        elif is_charter:
            text = self.preprocess_charter(text)
            lang_info = self.detect_charter_language(text)
            splitter = self.charter_splitter
        else:
            lang_info = None
            splitter = self.splitter
        
        # Découpage en chunks
        chunks = splitter.split_text(text)
        
        if not chunks:
            return 0
        
        # Génération des embeddings (GPU accéléré)
        embeddings = self.model.encode(
            chunks,
            batch_size=32,  # Optimisé pour 8GB VRAM
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        # Préparation des métadonnées enrichies
        ids = [f"{file_path.stem}_{i}_{hash(chunk)%10000}" for i, chunk in enumerate(chunks)]
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            metadata = {
                "source": str(file_path),
                "filename": file_path.name,
                "chunk_id": i,
                "total_chunks": len(chunks),
                "file_type": file_path.suffix[1:],
                "is_charter": is_charter,
                "is_cartulary": is_cartulary,
                "is_academic": is_academic
            }
            
            # Métadonnées des notes (pour documents académiques)
            if is_academic and footnote_metadata['has_footnotes']:
                # Compter les notes présentes dans ce chunk
                chunk_notes = re.findall(r'\[Note (\d+):', chunk)
                metadata.update({
                    'has_footnotes': len(chunk_notes) > 0,
                    'footnote_count': len(chunk_notes),
                    'footnote_numbers': ','.join(chunk_notes) if chunk_notes else None
                })
            
            # Métadonnées linguistiques pour chartes et cartulaires
            if (is_charter or is_cartulary) and lang_info:
                metadata.update({
                    "latin_ratio": round(lang_info['latin'], 3),
                    "french_ratio": round(lang_info['french'], 3),
                    "is_mixed": lang_info['mixed'],
                    "dominant_lang": lang_info['dominant']
                })
            
            # Métadonnées spécifiques aux cartulaires
            if is_cartulary and cartulary_metadata:
                metadata.update({
                    "institution": cartulary_metadata.get('institution'),
                    "estimated_total_acts": cartulary_metadata.get('total_acts_estimated'),
                    "date_range": str(cartulary_metadata.get('date_range', [])) if cartulary_metadata.get('date_range') else None
                })
                
                # Tenter d'identifier le numéro d'acte pour ce chunk
                if acts_info:
                    chunk_start_pos = sum(len(c) for c in chunks[:i])
                    # Trouver l'acte le plus proche avant ce chunk
                    relevant_acts = [a for a in acts_info if a['position'] <= chunk_start_pos]
                    if relevant_acts:
                        current_act = relevant_acts[-1]
                        metadata['act_number'] = current_act['number']
            
            metadatas.append(metadata)
        
        # Ajout à la base vectorielle
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )
        
        return len(chunks)
    
    def process_directory(self, directory_path: str, extensions: List[str] = None):
        """
        Traite tous les documents d'un répertoire et ses sous-répertoires
        
        Args:
            directory_path: Chemin du répertoire contenant les documents
            extensions: Liste d'extensions à traiter (défaut: .pdf, .txt, .md)
        """
        if extensions is None:
            extensions = ['.pdf', '.txt', '.md']
        
        directory = Path(directory_path)
        if not directory.exists():
            raise ValueError(f"Le répertoire {directory_path} n'existe pas")
        
        # Collecte des fichiers
        files = []
        for ext in extensions:
            files.extend(directory.rglob(f"*{ext}"))
        
        print(f"\n📚 {len(files)} fichiers trouvés")
        print(f"📂 Extensions: {', '.join(extensions)}")
        print(f"🔧 Device: {self.device.upper()}\n")
        
        # Traitement avec barre de progression
        for file_path in tqdm(files, desc="Vectorisation", unit="fichier"):
            chunks_count = self.process_document(file_path)
            
            if chunks_count > 0:
                self.stats['files_processed'] += 1
                self.stats['total_chunks'] += chunks_count
                tqdm.write(f"✓ {file_path.name}: {chunks_count} chunks")
        
        # Affichage des statistiques finales
        self._print_stats()
    
    def _print_stats(self):
        """Affiche les statistiques de traitement"""
        print("\n" + "="*60)
        print("📊 STATISTIQUES DE VECTORISATION")
        print("="*60)
        print(f"✅ Fichiers traités: {self.stats['files_processed']}")
        print(f"📝 Total de chunks: {self.stats['total_chunks']}")
        print(f"📍 Vecteurs dans la DB: {self.collection.count()}")
        
        if self.stats['failed_files']:
            print(f"\n❌ Fichiers échoués ({len(self.stats['failed_files'])}):")
            for f in self.stats['failed_files'][:5]:
                print(f"   - {f}")
            if len(self.stats['failed_files']) > 5:
                print(f"   ... et {len(self.stats['failed_files'])-5} autres")
        print("="*60 + "\n")
    
    def search(self, query: str, n_results: int = 5, filter_metadata: Dict = None):
        """
        Recherche sémantique dans le corpus
        
        Args:
            query: Question ou recherche
            n_results: Nombre de résultats
            filter_metadata: Filtres sur les métadonnées 
                Ex: {"is_charter": True}
                Ex: {"is_cartulary": True}
                Ex: {"institution": "saint-denis"}
                Ex: {"dominant_lang": "latin"}
                Ex: {"file_type": "pdf"}
        """
        # Génération de l'embedding de la requête
        query_embedding = self.model.encode([query], convert_to_numpy=True)[0]
        
        # Recherche
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=filter_metadata
        )
        
        return results
    
    def search_by_language(self, query: str, language: str = 'mixed', n_results: int = 5):
        """
        Recherche spécifique par langue dans les chartes/cartulaires
        
        Args:
            query: Recherche
            language: 'latin', 'french', 'mixed'
            n_results: Nombre de résultats
        """
        if language == 'mixed':
            filter_meta = {"is_mixed": True}
        else:
            filter_meta = {"dominant_lang": language}
        
        return self.search(query, n_results, filter_meta)
    
    def search_in_cartulary(self, query: str, institution: str = None, 
                           act_number: str = None, n_results: int = 5):
        """
        Recherche spécifique dans les cartulaires
        
        Args:
            query: Recherche
            institution: Nom de l'institution (ex: 'saint-denis', 'cluny')
            act_number: Numéro d'acte spécifique
            n_results: Nombre de résultats
        """
        filter_meta = {"is_cartulary": True}
        
        if institution:
            filter_meta["institution"] = institution
        
        if act_number:
            filter_meta["act_number"] = str(act_number)
        
        return self.search(query, n_results, filter_meta)
    
    def display_results(self, results, max_chars: int = 300):
        """Affiche les résultats de recherche de manière lisible"""
        print("\n" + "="*80)
        print("🔍 RÉSULTATS DE RECHERCHE")
        print("="*80 + "\n")
        
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ), 1):
            # En-tête du résultat
            print(f"[{i}] 📄 {metadata['filename']} (chunk {metadata['chunk_id']}/{metadata['total_chunks']})")
            print(f"    📊 Similarité: {1 - distance:.3f}")
            
            # Type de document
            doc_type = []
            if metadata.get('is_cartulary'):
                doc_type.append("📚 Cartulaire")
                if metadata.get('institution'):
                    doc_type.append(f"({metadata['institution']})")
                if metadata.get('act_number'):
                    doc_type.append(f"Acte n°{metadata['act_number']}")
            elif metadata.get('is_charter'):
                doc_type.append("📜 Charte")
            elif metadata.get('is_academic'):
                doc_type.append("📖 Document académique")
            
            if doc_type:
                print(f"    {' '.join(doc_type)}")
            
            # Notes de bas de page (documents académiques)
            if metadata.get('has_footnotes'):
                note_count = metadata.get('footnote_count', 0)
                note_nums = metadata.get('footnote_numbers', '')
                print(f"    📝 Contient {note_count} note(s): [{note_nums}]")
            
            # Informations linguistiques
            if metadata.get('is_charter') or metadata.get('is_cartulary'):
                lang_info = []
                if metadata.get('dominant_lang'):
                    lang_icon = "🇻🇦" if metadata['dominant_lang'] == 'latin' else "🇫🇷"
                    lang_info.append(f"{lang_icon} {metadata['dominant_lang'].capitalize()}")
                if metadata.get('is_mixed'):
                    lang_info.append("(mixte)")
                if metadata.get('latin_ratio') is not None:
                    lang_info.append(f"Latin: {metadata['latin_ratio']*100:.0f}%")
                if metadata.get('french_ratio') is not None:
                    lang_info.append(f"FR: {metadata['french_ratio']*100:.0f}%")
                
                if lang_info:
                    print(f"    {' '.join(lang_info)}")
            
            # Contenu
            print(f"    💬 {doc[:max_chars]}{'...' if len(doc) > max_chars else ''}")
            print()


# ============================================================================
# EXEMPLE D'UTILISATION
# ============================================================================

if __name__ == "__main__":
    
    # 1. INITIALISATION
    # Modèles recommandés selon vos besoins:
    # - 'intfloat/multilingual-e5-large' : meilleur qualité (1024 dim)
    # - 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2' : équilibré (768 dim)
    # - 'dangvantuan/sentence-camembert-large' : spécialisé français (768 dim)
    
    vectorizer = HistoricalDocVectorizer(
        db_path="./vector_db_historique",
        model_name='intfloat/multilingual-e5-large'
    )
    
    # 2. VECTORISATION
    # Remplacez par le chemin de vos documents
    vectorizer.process_directory(
        directory_path="./mes_documents_historiques",
        extensions=['.pdf', '.txt', '.md']
    )
    
    # 3. RECHERCHE SÉMANTIQUE
    print("\n🔍 Test de recherche...")
    
    # Recherche générale
    query = "donations de terres dans les cartulaires médiévaux"
    results = vectorizer.search(query, n_results=5)
    vectorizer.display_results(results)
    
    # 4. RECHERCHE SPÉCIFIQUE DANS LES CHARTES
    print("\n🔍 Recherche dans les chartes en latin...")
    results_latin = vectorizer.search_by_language(
        query="donatio terrae ecclesiae",
        language='latin',
        n_results=3
    )
    vectorizer.display_results(results_latin)
    
    # 5. RECHERCHE DANS LES CARTULAIRES
    print("\n📚 Recherche dans les cartulaires...")
    results_cart = vectorizer.search(
        query="privilegium monasterium abbas",
        n_results=5,
        filter_metadata={"is_cartulary": True}
    )
    vectorizer.display_results(results_cart)
    
    # Recherche dans un cartulaire spécifique
    print("\n📚 Recherche dans le cartulaire de Saint-Denis...")
    results_sd = vectorizer.search_in_cartulary(
        query="donatio rex Francia",
        institution="saint-denis",
        n_results=3
    )
    vectorizer.display_results(results_sd)
    
    # 6. RECHERCHE AVEC FILTRES AVANCÉS
    # Uniquement les chartes (exclut cartulaires et articles)
    # results_charters_only = vectorizer.search(
    #     query="seigneur abbaye",
    #     n_results=5,
    #     filter_metadata={"is_charter": True, "is_cartulary": False}
    # )
    
    print("✅ Vectorisation terminée ! La base est prête à l'emploi.")
