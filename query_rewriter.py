from typing import List, Dict, Any
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

class QueryRewriter:
    def __init__(self, llm):
        self.llm = llm
        self.rewrite_prompt = self._create_rewrite_prompt()
        
    def _create_rewrite_prompt(self):
        return ChatPromptTemplate.from_messages([
            ("system", """You are a helpful query rewriter. Your task is to rephrase the user's current query to be more explicit by incorporating relevant context from the chat history.
            
            Rewrite rules:
            1. If the query contains pronouns (he, she, it, they, them, this, that, these, those), replace them with the actual entities they refer to from the chat history.
            2. If the query is a follow-up question that depends on previous context, make the context explicit.
            3. Keep the rewritten query concise and clear.
            4. If no context is needed, return the original query as is.
            5. If the query is already clear and self-contained, return it as is.
            
            Only return the rewritten query, nothing else.
            
            Chat History (most recent first):
            {chat_history}
            
            Current Query: {query}
            
            Rewritten Query:""")
        ])
    
    def _format_chat_history(self, messages: List[Dict[str, Any]]) -> str:
        """Format chat history into a string for the prompt."""
        formatted = []
        for msg in messages[-5:]:  # Only use last 5 messages for context
            if isinstance(msg, HumanMessage) or msg.get('role') == 'user':
                formatted.append(f"User: {msg.content if hasattr(msg, 'content') else msg.get('content')}")
            elif isinstance(msg, AIMessage) or msg.get('role') == 'assistant':
                formatted.append(f"Assistant: {msg.content if hasattr(msg, 'content') else msg.get('content')}")
        return "\n".join(formatted)
    
    async def rewrite_query(self, query: str, chat_history: List[Dict[str, Any]]) -> str:
        """Rewrite the query using context from chat history if needed."""
        if not chat_history:
            return query
            
        formatted_history = self._format_chat_history(chat_history)
        
        chain = self.rewrite_prompt | self.llm | StrOutputParser()
        
        try:
            rewritten = await chain.ainvoke({
                "chat_history": formatted_history,
                "query": query
            })
            # Clean up any extra whitespace or quotes
            return rewritten.strip('"\' ')
        except Exception as e:
            print(f"Error rewriting query: {e}")
            return query

# Example usage:
# rewriter = QueryRewriter(llm)
# rewritten_query = await rewriter.rewrite_query("What about his age?", chat_history)
