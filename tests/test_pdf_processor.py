import pytest
import os
from src.pdf_processor import PaperProcessor


class TestPaperProcessor:
    def test_load_single_pdf(self):
        pdf_path = os.path.join('papers', '1301.2158v1.pdf')
        if not os.path.exists(pdf_path):
            pytest.skip('PDF file not found')
        processor = PaperProcessor(chunk_size=500)
        chunks = processor.load_pdf(pdf_path)
        assert len(chunks) > 0
        assert chunks[0].metadata['paper_title'] == '1301.2158v1'

    def test_chunk_metadata(self):
        pdf_path = os.path.join('papers', '1301.2158v1.pdf')
        if not os.path.exists(pdf_path):
            pytest.skip('PDF file not found')
        processor = PaperProcessor(chunk_size=500)
        chunks = processor.load_pdf(pdf_path)
        for chunk in chunks:
            assert 'source' in chunk.metadata
            assert 'paper_title' in chunk.metadata
            assert 'chunk_index' in chunk.metadata

    def test_empty_directory(self):
        processor = PaperProcessor(chunk_size=500)
        chunks = processor.load_batch('nonexistent_dir')
        assert len(chunks) == 0
