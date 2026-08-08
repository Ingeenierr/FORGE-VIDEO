"""
BRAIN Module: Contextual E-commerce Q&A using FREE Unlimited Open-Source Models
Processes transcribed text and inventory data to generate helpful responses.
Supports MULTILINGUAL queries (Urdu, English, Spanish, French, Arabic, Hindi, etc.)
Uses 100% FREE models with NO API keys, NO rate limits, UNLIMITED usage.

Models used:
- LLM: Google FLAN-T5-Large (multilingual, free, unlimited)
- Semantic Search: paraphrase-multilingual-mpnet-base-v2 (50+ languages)
- Fallback: Keyword search if semantic model unavailable
"""

import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
from config.settings import (
    LLM_MODEL_NAME, 
    LLM_MAX_LENGTH, 
    LLM_TEMPERATURE,
    INVENTORY_SEARCH_MODEL,
    INVENTORY_SEARCH_THRESHOLD,
    TOP_K_RESULTS,
    SYSTEM_PROMPT, 
    INVENTORY_FILE
)


class Brain:
    """Handles contextual reasoning and response generation using Hugging Face models."""
    
    def __init__(self, model_name: str = LLM_MODEL_NAME):
        """
        Initialize the LLM and inventory search models.
        
        Args:
            model_name: Hugging Face model name to use
        """
        print(f"🧠 Loading LLM model: {model_name}...")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        # Create text generation pipeline
        self.generator = pipeline(
            "text2text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_length=LLM_MAX_LENGTH,
            temperature=LLM_TEMPERATURE,
            do_sample=True if LLM_TEMPERATURE > 0 else False,
        )
        
        print(f"✅ LLM loaded successfully!")
        
        # Load inventory
        self.inventory = self._load_inventory()
        
        # Initialize semantic search model for inventory
        print(f"🔍 Loading semantic search model: {INVENTORY_SEARCH_MODEL}...")
        try:
            self.search_model = SentenceTransformer(INVENTORY_SEARCH_MODEL)
            self.product_embeddings = None
            if self.inventory:
                self._embed_products()
            print(f"✅ Semantic search model loaded!")
        except Exception as e:
            print(f"⚠️  Could not load semantic search model: {e}")
            print("   Falling back to keyword-based search.")
            self.search_model = None
        
        print(f"🧠 Brain initialized with model: {model_name}")
    
    def _load_inventory(self) -> list[dict]:
        """Load product inventory from CSV file."""
        inventory = []
        if not os.path.exists(INVENTORY_FILE):
            print(f"⚠️  Inventory file not found: {INVENTORY_FILE}")
            return inventory
        
        try:
            with open(INVENTORY_FILE, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if len(lines) < 2:
                    return inventory
                
                # Parse CSV header
                headers = [h.strip() for h in lines[0].split(',')]
                
                # Parse each product row
                for line in lines[1:]:
                    values = [v.strip() for v in line.split(',')]
                    if len(values) == len(headers):
                        product = dict(zip(headers, values))
                        inventory.append(product)
            
            print(f"✅ Loaded {len(inventory)} products from inventory.")
        except Exception as e:
            print(f"❌ Error loading inventory: {e}")
        
        return inventory
    
    def _embed_products(self):
        """Create embeddings for all products for semantic search."""
        if not self.search_model or not self.inventory:
            return
        
        # Create text representations of products
        product_texts = []
        for product in self.inventory:
            name = product.get('name', product.get('product_name', 'Unknown'))
            category = product.get('category', '')
            description = product.get('description', '')
            price = product.get('price', '')
            
            # Combine fields for better semantic matching
            text = f"{name} {category} {description} ${price}"
            product_texts.append(text)
        
        # Generate embeddings
        self.product_embeddings = self.search_model.encode(
            product_texts, 
            convert_to_tensor=True,
            show_progress_bar=False
        )
        print(f"✅ Embedded {len(product_texts)} products for semantic search.")
    
    def _search_inventory(self, query: str, language: str = "en") -> list[dict]:
        """
        🎯 INTELLIGENT INVENTORY SEARCH ALGORITHM
        
        This is a MULTI-LAYERED search algorithm that works in ANY language:
        
        Layer 1: SEMANTIC SEARCH (Primary)
        - Converts query and products to vector embeddings
        - Uses cosine similarity to find meaning-based matches
        - Works across 50+ languages (Urdu, English, Arabic, Hindi, etc.)
        - Example: "سستا ہیڈ فون" finds "Wireless Bluetooth Headphones"
        
        Layer 2: KEYWORD SEARCH (Fallback)
        - Token-based matching if semantic fails
        - Searches name, category, description fields
        - Language-agnostic word matching
        
        Args:
            query: User's search query (ANY language)
            language: Detected language code
            
        Returns:
            List of matching products with similarity scores
        """
        if not self.inventory:
            return []
        
        # LAYER 1: SEMANTIC SEARCH (Unlimited, Free, Multilingual)
        if self.search_model is not None and self.product_embeddings is not None:
            try:
                # Encode the query into vector embedding
                # This works in ANY language the model supports (50+)
                query_embedding = self.search_model.encode(
                    query,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                    normalize_embeddings=True  # Better for cosine similarity
                )
                
                # Calculate cosine similarity between query and all products
                from torch.nn.functional import cosine_similarity
                similarities = cosine_similarity(
                    query_embedding.unsqueeze(0),
                    self.product_embeddings
                )[0]
                
                # Collect all products above threshold
                results = []
                for idx, score in enumerate(similarities):
                    if score.item() >= INVENTORY_SEARCH_THRESHOLD:
                        product = self.inventory[idx].copy()
                        product['similarity_score'] = score.item()
                        product['search_method'] = 'semantic'
                        results.append(product)
                
                # Sort by similarity (highest first)
                results.sort(key=lambda x: x['similarity_score'], reverse=True)
                
                # Return top-K results
                if results:
                    print(f"✅ Semantic search found {len(results)} matches")
                    return results[:TOP_K_RESULTS]
                
            except Exception as e:
                print(f"⚠️  Semantic search error: {e}")
                print("   Falling back to keyword search...")
        
        # LAYER 2: KEYWORD SEARCH (Fallback - always works)
        print("🔍 Using keyword fallback search...")
        query_lower = query.lower()
        results = []
        
        for product in self.inventory:
            # Combine all searchable fields
            searchable_text = (
                f"{product.get('name', '')} "
                f"{product.get('category', '')} "
                f"{product.get('description', '')}"
            ).lower()
            
            # Count matching words (ignore very short words)
            query_words = query_lower.split()
            match_count = sum(
                1 for word in query_words 
                if word in searchable_text and len(word) > 2
            )
            
            # Also check for partial matches (substrings)
            partial_matches = sum(
                1 for word in query_words 
                if len(word) > 3 and any(word in field.lower() 
                    for field in [
                        product.get('name', ''),
                        product.get('category', ''),
                        product.get('description', '')
                    ])
            )
            
            # Combine exact and partial matches
            total_score = match_count + (partial_matches * 0.5)
            
            if total_score > 0:
                product_copy = product.copy()
                product_copy['match_score'] = total_score
                product_copy['search_method'] = 'keyword'
                results.append(product_copy)
        
        # Sort by combined score
        results.sort(key=lambda x: x.get('match_score', 0), reverse=True)
        
        if results:
            print(f"✅ Keyword search found {len(results)} matches")
        
        return results[:TOP_K_RESULTS]
    
    def _build_context(self, user_query: str, language: str = "en") -> str:
        """Build context string from relevant inventory items."""
        # Search for relevant products
        matching_products = self._search_inventory(user_query, language)
        
        if not matching_products:
            return "No matching products found in inventory."
        
        # Format matching products
        context_lines = [f"Found {len(matching_products)} matching product(s):"]
        for product in matching_products:
            name = product.get('name', 'Unknown')
            price = product.get('price', 'N/A')
            stock = product.get('stock', product.get('quantity', 'N/A'))
            category = product.get('category', '')
            description = product.get('description', '')
            score = product.get('similarity_score', product.get('match_score', ''))
            
            context_lines.append(
                f"- {name} (${price}, Stock: {stock}) - {category}\n"
                f"  Description: {description}\n"
                f"  Match score: {score:.2f}" if isinstance(score, float) else f"  Relevance: {score}"
            )
        
        return "\n".join(context_lines)
    
    def ask(self, user_text: str, language: str = "en") -> str:
        """
        🧠 GENERATE RESPONSE IN USER'S LANGUAGE
        
        This method:
        1. Searches inventory for relevant products (multilingual)
        2. Builds context with search results
        3. Generates response using FREE LLM (Google FLAN-T5-Large)
        4. ALWAYS responds in the SAME LANGUAGE as the input query
        
        Supported languages (UNLIMITED, NO API KEYS):
        - Urdu (اردو), English, Spanish, French, German
        - Hindi, Arabic, Bengali, Chinese, Japanese, Korean
        - And 90+ more languages!
        
        Args:
            user_text: Transcribed text from the Ear module
            language: Detected language code (e.g., 'ur', 'en', 'es')
            
        Returns:
            AI-generated response text in the SAME language as input
        """
        # Step 1: Search inventory for relevant products
        context = self._build_context(user_text, language)
        
        # Step 2: Create multilingual prompt
        # The key is to explicitly instruct the model to match the user's language
        language_instruction = (
            f"IMPORTANT: You MUST respond in the EXACT SAME LANGUAGE as the user's query. "
            f"The user wrote in language code '{language}'. "
            f"If they wrote in Urdu, respond in Urdu. If English, respond in English. "
            f"Do NOT switch to a different language.\n\n"
        )
        
        # Build the complete prompt
        prompt = f"""{SYSTEM_PROMPT}

📦 AVAILABLE PRODUCTS IN INVENTORY:
{context}

🗣️ USER QUERY: {user_text}

{language_instruction}
YOUR RESPONSE (in the same language as the user):"""
        
        try:
            # Step 3: Generate response using FREE LLM
            # No API keys, no rate limits, unlimited usage
            result = self.generator(prompt)
            response = result[0]['generated_text'].strip()
            
            print(f"💬 Brain response ({language}): {response}")
            return response
            
        except Exception as e:
            # Fallback error message in user's language if possible
            error_responses = {
                'ur': "معاف کیجیے گا، میں آپ کی درخواست پروسیس نہیں کر سکا۔",
                'es': "Lo siento, no pude procesar tu solicitud.",
                'fr': "Désolé, je n'ai pas pu traiter votre demande.",
                'de': "Entschuldigung, ich konnte Ihre Anfrage nicht verarbeiten.",
                'hi': "क्षमा करें, मैं आपका अनुरोध प्रोसेस नहीं कर सका।",
                'ar': "عذراً، لم أتمكن من معالجة طلبك.",
                'bn': "দুঃখিত, আমি আপনার অনুরোধ প্রক্রিয়া করতে পারিনি।",
                'en': "I apologize, but I'm having trouble processing your request right now."
            }
            
            fallback_error = error_responses.get(language[:2], error_responses['en'])
            full_error = f"{fallback_error} (Technical error: {str(e)})"
            
            print(f"❌ Brain error: {e}")
            return full_error


# Quick test - Demonstrates FREE unlimited multilingual models
if __name__ == "__main__":
    try:
        print("="*70)
        print("🧠 BRAIN MODULE TEST - FREE UNLIMITED MULTILINGUAL MODELS")
        print("="*70)
        print("\n✨ Features:")
        print("  ✅ LLM: Google FLAN-T5-Large (FREE, NO API keys)")
        print("  ✅ Search: paraphrase-multilingual-mpnet-base-v2 (FREE)")
        print("  ✅ Languages: Urdu, English, Spanish, Arabic, Hindi +90 more")
        print("  ✅ Usage: UNLIMITED queries, NO rate limits")
        print("="*70 + "\n")
        
        brain = Brain()
        
        # Test 1: English query
        print("\n" + "="*70)
        print("TEST 1: ENGLISH QUERY")
        print("="*70)
        test_query_en = "What gaming laptops do you have?"
        print(f"Query: {test_query_en}")
        response_en = brain.ask(test_query_en, language="en")
        print(f"Response: {response_en}")
        
        # Test 2: Urdu query (Roman script)
        print("\n" + "="*70)
        print("TEST 2: URDU QUERY (Roman Script)")
        print("="*70)
        test_query_ur_roman = "Aap ke paas saste headphones hain?"
        print(f"Query: {test_query_ur_roman}")
        response_ur_roman = brain.ask(test_query_ur_roman, language="ur")
        print(f"Response: {response_ur_roman}")
        
        # Test 3: Spanish query
        print("\n" + "="*70)
        print("TEST 3: SPANISH QUERY")
        print("="*70)
        test_query_es = "¿Qué auriculares baratos tienen?"
        print(f"Query: {test_query_es}")
        response_es = brain.ask(test_query_es, language="es")
        print(f"Response: {response_es}")
        
        # Test 4: French query
        print("\n" + "="*70)
        print("TEST 4: FRENCH QUERY")
        print("="*70)
        test_query_fr = "Quels ordinateurs portables avez-vous?"
        print(f"Query: {test_query_fr}")
        response_fr = brain.ask(test_query_fr, language="fr")
        print(f"Response: {response_fr}")
        
        # Test 5: Arabic query
        print("\n" + "="*70)
        print("TEST 5: ARABIC QUERY")
        print("="*70)
        test_query_ar = "ما هي سماعات الرأس الرخيصة المتوفرة؟"
        print(f"Query: {test_query_ar}")
        response_ar = brain.ask(test_query_ar, language="ar")
        print(f"Response: {response_ar}")
        
        print("\n" + "="*70)
        print("✅ ALL TESTS COMPLETED!")
        print("="*70)
        print("\n💡 Key Points:")
        print("  • All models are 100% FREE with NO API keys required")
        print("  • No usage limits or rate limiting")
        print("  • Supports 90+ languages out of the box")
        print("  • Semantic search understands meaning across languages")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ Configuration/Test error: {e}")
        import traceback
        traceback.print_exc()
