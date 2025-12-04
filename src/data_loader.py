"""
Data Loader for Kaggle News Articles Dataset
Downloads and prepares the news articles for indexing
"""

import pandas as pd
import os
from pathlib import Path
import requests
from tqdm import tqdm


class NewsArticlesLoader:
    """
    Load and prepare news articles from Kaggle dataset.
    """
    
    def __init__(self, data_dir: str = "data/news_articles"):
        """
        Initialize the loader.
        
        Args:
            data_dir: Directory to store the dataset
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.data_dir / "articles.csv"
        
    def load_from_csv(self, csv_path: str = None) -> pd.DataFrame:
        """
        Load news articles from CSV file.
        
        Args:
            csv_path: Path to CSV file (if None, uses default path)
            
        Returns:
            DataFrame with news articles
        """
        if csv_path:
            self.csv_path = Path(csv_path)
        
        if not self.csv_path.exists():
            print(f"❌ CSV file not found at: {self.csv_path}")
            print("\n📥 Please download the dataset from:")
            print("   https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles")
            print(f"\n   And place the CSV file in: {self.data_dir}")
            raise FileNotFoundError(f"Dataset not found at {self.csv_path}")
        
        print(f"📂 Loading dataset from: {self.csv_path}")
        
        # Try different encodings
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
        df = None
        
        for encoding in encodings:
            try:
                df = pd.read_csv(self.csv_path, encoding=encoding, on_bad_lines='skip')
                print(f"✓ Successfully loaded with encoding: {encoding}")
                break
            except (UnicodeDecodeError, pd.errors.ParserError) as e:
                print(f"  ✗ Failed with {encoding}, trying next...")
                continue
        
        if df is None:
            raise ValueError("Could not load CSV with any standard encoding")
        
        print(f"✓ Loaded {len(df)} articles")
        print(f"✓ Columns: {list(df.columns)}")
        
        return df
    
    def prepare_documents(self, df: pd.DataFrame, text_column: str = None, 
                         title_column: str = None, max_docs: int = None) -> list:
        """
        Prepare documents for indexing.
        
        Args:
            df: DataFrame with articles
            text_column: Name of column containing article text
            title_column: Name of column containing article title
            max_docs: Maximum number of documents to process (None = all)
            
        Returns:
            List of (doc_id, content, metadata) tuples
        """
        # Auto-detect columns if not specified
        if text_column is None:
            # Common column names for text content
            possible_text_cols = ['text', 'content', 'article', 'body', 'description']
            for col in possible_text_cols:
                if col in df.columns:
                    text_column = col
                    break
            
            if text_column is None:
                # Use the longest text column
                text_lengths = {col: df[col].astype(str).str.len().mean() 
                              for col in df.columns}
                text_column = max(text_lengths, key=text_lengths.get)
        
        if title_column is None:
            # Common column names for titles
            possible_title_cols = ['title', 'headline', 'heading']
            for col in possible_title_cols:
                if col in df.columns:
                    title_column = col
                    break
        
        print(f"\n📋 Using columns:")
        print(f"   Text: {text_column}")
        print(f"   Title: {title_column if title_column else 'N/A'}")
        
        # Limit number of documents if specified
        if max_docs:
            df = df.head(max_docs)
            print(f"\n⚠️  Processing first {max_docs} documents only")
        
        # Prepare documents
        documents = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Preparing documents"):
            doc_id = idx + 1
            
            # Get text content
            content = str(row[text_column]) if pd.notna(row[text_column]) else ""
            
            # Skip empty documents
            if not content or len(content.strip()) < 50:
                continue
            
            # Add title to content for better retrieval
            if title_column and pd.notna(row[title_column]):
                title = str(row[title_column])
                content = f"{title}. {content}"
            else:
                title = content[:100]  # Use first 100 chars as title
            
            # Create metadata
            metadata = {
                'title': title if title_column and pd.notna(row[title_column]) else content[:100],
                'source': 'news_articles',
                'doc_index': idx
            }
            
            # Add any other columns as metadata
            for col in df.columns:
                if col not in [text_column, title_column] and pd.notna(row[col]):
                    metadata[col] = row[col]
            
            documents.append((doc_id, content, metadata))
        
        print(f"\n✓ Prepared {len(documents)} valid documents")
        
        return documents
    
    def get_sample_queries(self, df: pd.DataFrame, n: int = 10) -> list:
        """
        Generate sample queries from the dataset.
        
        Args:
            df: DataFrame with articles
            n: Number of sample queries
            
        Returns:
            List of sample queries
        """
        queries = []
        
        # Extract keywords from titles (if available)
        title_col = None
        for col in ['title', 'headline', 'heading']:
            if col in df.columns:
                title_col = col
                break
        
        if title_col:
            # Sample random titles and extract key phrases
            sample_titles = df[title_col].dropna().sample(min(n * 2, len(df)))
            
            for title in sample_titles:
                # Extract first few words as query
                words = str(title).split()[:5]
                query = ' '.join(words)
                queries.append(query)
                
                if len(queries) >= n:
                    break
        
        return queries[:n]
    
    def get_dataset_statistics(self, df: pd.DataFrame) -> dict:
        """
        Get statistics about the dataset.
        
        Args:
            df: DataFrame with articles
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_articles': len(df),
            'columns': list(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
        }
        
        # Text length statistics
        text_cols = [col for col in df.columns if df[col].dtype == 'object']
        if text_cols:
            main_text_col = max(text_cols, 
                              key=lambda c: df[c].astype(str).str.len().mean())
            
            text_lengths = df[main_text_col].astype(str).str.len()
            stats['avg_article_length'] = text_lengths.mean()
            stats['min_article_length'] = text_lengths.min()
            stats['max_article_length'] = text_lengths.max()
        
        return stats


def download_instructions():
    """
    Print instructions to download the dataset.
    """
    print("\n" + "="*70)
    print("  DATASET DOWNLOAD INSTRUCTIONS")
    print("="*70)
    print("\n1. Go to: https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles")
    print("\n2. Click 'Download' button (you may need to sign in to Kaggle)")
    print("\n3. Extract the downloaded ZIP file")
    print("\n4. Place the CSV file in: data/news_articles/")
    print("\n5. Rename the file to: articles.csv")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    # Example usage
    loader = NewsArticlesLoader()
    
    try:
        # Load dataset
        df = loader.load_from_csv()
        
        # Show statistics
        stats = loader.get_dataset_statistics(df)
        print("\n📊 Dataset Statistics:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        # Prepare documents
        documents = loader.prepare_documents(df, max_docs=100)
        
        print(f"\n✓ Ready to index {len(documents)} documents")
        
        # Show sample
        print("\n📄 Sample Document:")
        doc_id, content, metadata = documents[0]
        print(f"   ID: {doc_id}")
        print(f"   Title: {metadata.get('title', 'N/A')[:100]}")
        print(f"   Content: {content[:200]}...")
        
    except FileNotFoundError:
        download_instructions()
