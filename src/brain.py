"""
BRAIN Module: Contextual E-commerce Q&A using Groq (Llama-3-70B)
Processes transcribed text and inventory data to generate helpful responses.
"""

import os
from groq import Groq
from config.settings import GROQ_API_KEY, GROQ_MODEL, GROQ_MAX_TOKENS, GROQ_TEMPERATURE, SYSTEM_PROMPT, INVENTORY_FILE


class Brain:
    """Handles contextual reasoning and response generation using Groq's LLM."""
    
    def __init__(self, api_key: str = None, model: str = GROQ_MODEL):
        """
        Initialize Groq client.
        
        Args:
            api_key: Groq API key (falls back to env var or settings)
            model: Model name to use
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY") or GROQ_API_KEY
        if not self.api_key:
            raise ValueError(
                "Groq API key not found. Set it via:\n"
                "1. Environment variable: export GROQ_API_KEY='your_key'\n"
                "2. config/settings.py: GROQ_API_KEY = 'your_key'"
            )
        
        self.client = Groq(api_key=self.api_key)
        self.model = model
        self.inventory = self._load_inventory()
        print(f"🧠 Brain initialized with model: {model}")
    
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
    
    def _build_context(self, user_query: str) -> str:
        """Build context string from inventory for the LLM."""
        if not self.inventory:
            return "No inventory data available."
        
        # Simple approach: include all inventory (can be optimized later)
        context_lines = ["Current store inventory:"]
        for product in self.inventory:
            # Format: ProductName - $Price (Stock: Qty) - Category
            name = product.get('name', product.get('product_name', 'Unknown'))
            price = product.get('price', 'N/A')
            stock = product.get('stock', product.get('quantity', 'N/A'))
            category = product.get('category', '')
            
            context_lines.append(f"- {name}: ${price} (In stock: {stock}) {category}")
        
        return "\n".join(context_lines)
    
    def ask(self, user_text: str, language: str = "en") -> str:
        """
        Generate a contextual response to user query.
        
        Args:
            user_text: Transcribed text from the Ear module
            language: Detected language code
            
        Returns:
            AI-generated response text
        """
        context = self._build_context(user_text)
        
        # Build the prompt with system instruction, context, and user query
        system_message = f"""{SYSTEM_PROMPT}

{context}

Respond in the same language as the user's query (detected: {language}).
Keep responses concise and natural for voice output."""

        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_text}
                ],
                model=self.model,
                max_tokens=GROQ_MAX_TOKENS,
                temperature=GROQ_TEMPERATURE,
            )
            
            response = chat_completion.choices[0].message.content.strip()
            print(f"💬 Brain response: {response}")
            return response
            
        except Exception as e:
            error_msg = f"I apologize, but I'm having trouble processing your request right now. Error: {str(e)}"
            print(f"❌ Brain error: {e}")
            return error_msg


# Quick test
if __name__ == "__main__":
    try:
        brain = Brain()
        test_query = "What laptops do you have in stock?"
        response = brain.ask(test_query)
        print(f"\nTest response: {response}")
    except ValueError as e:
        print(f"Configuration error: {e}")
