from pathlib import Path
from datetime import datetime, timedelta
import regex as re
import random, uuid, csv, json
from concept_engine.config import PACKAGE_ROOT

class BatchProgressBar:
    """ Progress bar for batch document processing. """
    def __init__(self, total_batches: int, batch_size: int, desc: str = "Processing batches"):
        from tqdm.auto import tqdm
        import time
        
        self.total_batches = total_batches
        self.batch_size = batch_size
        self.desc = desc
        self.start_time = time.perf_counter()
        self.total_docs_processed = 0
        self.pbar = None
        
    def __enter__(self):
        from tqdm.auto import tqdm
        self.pbar = tqdm(
            total=self.total_batches,
            desc=self.desc,
            unit="batch"
        )
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.pbar:
            self.pbar.close()
            
    def update(self, docs_in_batch: int):
        import time
        self.total_docs_processed += docs_in_batch
        elapsed_time = time.perf_counter() - self.start_time
        docs_per_second = self.total_docs_processed / elapsed_time
        
        self.pbar.set_postfix({
            ' docs/sec': f'{docs_per_second:.1f}' 
        })
        self.pbar.update(1)

class LanguageCodeLookup():

    def __init__(self):
        # Load the language code data file
        csv_path = PACKAGE_ROOT.joinpath("utils", "data", "iso_639-1.csv") # <-------- COUNTRY CODE DATA FILE PATH
        countries = []
        with open(csv_path, mode='r', encoding='utf-8') as file:
            csv_reader = csv.DictReader(file)
            for row in csv_reader:
                countries.append(row)

        # Create a lookup table of 639-1 two-letter language codes to names
        self.country_name_lookup = {item['639-1']: item['name'] for item in countries if '639-1' in item and 'name' in item}
        
        # Create a lookup table of 639-1 two-letter language codes to 639-2 three-letter codes
        self.country_code3_lookup = {item['639-1']: item['639-2'] for item in countries if '639-1' in item and '639-2' in item}

    def name_lookup(self, code): 
        """
        Converts a ISO-639-1 two-character language code to the common language name.
        
        Args:
            code (str): The language code.
        
        Returns:
            str: The common name of the language.
        """

        if code in self.country_name_lookup:
            return self.country_name_lookup[code] # Return the name
    
        # Otherwise, return the code
        return code

    def code3_lookup(self, code):
        """
        Converts a ISO-639-1 two-character language code to the three-letter code.
        
        Args:
            code (str): The language code.
        
        Returns:
            code3: The three-letter ISO code.
        """

        if code in self.country_code3_lookup:
            return self.country_code3_lookup[code] # Return the name
    
        # Otherwise, return the code
        return code

class LanguageFamilyLookup():
    """
    Returns the Glottolog language branch for a language given its corresponding 
    ISO 639-3 language code. See: https://glottolog.org/

    Example use:
        lang_fam_lookup = LanguageFamilyLookup()ypoetry show
        print(lang_fam_lookup.get_language_path('tgl'))
        print(lang_fam_lookup.get_language_path_short('tgl'))
        print(lang_fam_lookup.get_language_name('tgl'))
        print(lang_fam_lookup.get_language_path('foo'))

    Output:
        Austronesian/Malayo-Polynesian/Greater Central Philippine/Central Philippine/Tagalogic/Tagalog-Filipino/Tagalog
        Austronesian/Tagalog
        Tagalog
        Unknown ISO code

    TODO: Merge with LanguageCodeLookup above.
    """

    def __init__(self):
        json_path = PACKAGE_ROOT.joinpath('utils', 'data', 'iso_language_families.json') # <-------- LANGUAGE FAMILIES DATA FILE PATH
        with open(json_path, 'r', encoding='utf-8') as f:
            self.iso_language_map = json.load(f)

    def get_language_path(self, code):
        """Return the full Glottolog language path."""
        return  self.iso_language_map.get(code, "Unknown ISO code")
    
    def get_language_path_short(self, code):
        """Return just the root family and the language name."""
        lang_path = self.iso_language_map.get(code, "Unknown ISO code")
        if lang_path != "Unknown ISO code":
            lang_path_root = lang_path.split("/")[0]
            lang_path_leaf = lang_path.rpartition("/")[-1]
            return lang_path_root + '/' + lang_path_leaf
        else:
            return lang_path
    
    def get_language_name(self, code):
        """Return just the language name."""
        lang_path = self.iso_language_map.get(code, "Unknown ISO code")
        if lang_path != "Unknown ISO code":
            lang_path_leaf = lang_path.rpartition("/")[-1]
            return lang_path_leaf
        else:
            return lang_path

def generate_id(
    prefix: str = "",
    include_timestamp: bool = True,
    timestamp_format: str = "%Y%m%d_%H%M%S%f",
    uuid_length: int = 8,
    separator: str = "_"
) -> str:
    """
    Generate a configurable unique identifier
    
    Args:
        prefix (str): Optional prefix
        include_timestamp (bool): Whether to include timestamp
        uuid_length (int): Length of UUID portion (max 32)
        timestamp_format (str): Custom datetime format
        separator (str): Separator between parts
        
    Returns:
        str: A unique identifier according to specified format
    """
    parts = []
    
    if prefix:
        parts.append(prefix)
        
    if include_timestamp:
        timestamp = datetime.now().strftime(timestamp_format)
        parts.append(timestamp)
        
    unique_id = str(uuid.uuid4().hex[:min(32, uuid_length)])
    parts.append(unique_id)
    
    return separator.join(parts)

def sanitize_name(name: str) -> str:
    """Convert input string to a filesystem-safe format."""
    return re.sub(r'[^\w\-]', '_', name).lower()

def random_date(start_time: datetime, end_time: datetime, include_time: bool = True) -> datetime:
    """Generate a random datetime between start_time and end_time"""
    delta = end_time - start_time
    random_seconds = random.randint(0, int(delta.total_seconds()))
    random_time = start_time + timedelta(seconds=random_seconds)
    
    if not include_time:
        # If we don't want time component, set to midnight but preserve timezone
        random_time = datetime.combine(random_time.date(), 
                                     datetime.min.time(), 
                                     tzinfo=random_time.tzinfo)
    
    return random_time

def has_at_least_n_words(
    text: str, 
    num_words: int=5
) -> bool:
    """
    Determines if an input string contains a minimum number of words.
    
    Args:
        text (str): The string to check.
        num_words: The minimum number of words. Defaults to 5.
        
    Returns:
        bool: Whether or not the string meets the minimum word length criterion.
    """
    # Regular expression to find words made of alphabet characters
    # \b represents a word boundary, ensuring that we're matching full words
    # \p{L}+ matches one or more Unicode letters, making up a word
    word_pattern = re.compile(r'\b\p{L}+\b', re.UNICODE)

    # Find all matches of the word pattern in the text
    words = word_pattern.findall(text)

    # Check if the string has the minimum  number of words
    return len(words) >= num_words

def is_url(
    string: str
) -> bool:
    """
    Determines if an input string matches the pattern of a URL.
    
    Args:
        string (str): The string to check.
        
    Returns:
        bool: Whether or not the string is  URL.
    """
    # Define a regex pattern for matching URLs
    url_pattern = re.compile(
        r'^(https?://)?'               # Optional scheme (http or https)
        r'(www\.)?'                    # Optional www.
        r'[a-zA-Z0-9.-]+'              # Domain name
        r'\.[a-zA-Z]{2,}'              # Top-level domain
        r'(:\d+)?'                     # Optional port
        r'(/[a-zA-Z0-9._%+-]*)*'       # Optional path
        r'(\?[a-zA-Z0-9&=_%+-]*)?'     # Optional query parameters
        r'(#[-a-zA-Z0-9_]*)?$'         # Optional fragment
    )

    # Check if the entire string matches the URL pattern
    return bool(url_pattern.fullmatch(string))
