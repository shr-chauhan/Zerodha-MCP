#!/usr/bin/env python
# client.py
import os
import sys
import asyncio
import logging
import argparse
import time
from agno.models.openai import OpenAIChat
from agno.agent import Agent
from agno.tools.mcp import MCPTools
from mcp import ClientSession
from rich.console import Console
from rich.prompt import Prompt
from rich.theme import Theme
from typing import Optional
from contextlib import AsyncExitStack
from mcp import ClientSession
from mcp.client.sse import sse_client
from dotenv import load_dotenv

# Silence all logging
class SilentFilter(logging.Filter):
    def filter(self, record):
        return False

# Configure root logger to be silent
root_logger = logging.getLogger()
root_logger.addFilter(SilentFilter())
root_logger.setLevel(logging.CRITICAL)

# Silence specific loggers
for logger_name in ['agno', 'httpx', 'urllib3', 'asyncio']:
    logger = logging.getLogger(logger_name)
    logger.addFilter(SilentFilter())
    logger.setLevel(logging.CRITICAL)
    logger.propagate = False

# Redirect stdout/stderr for the agno library
class DevNull:
    def write(self, msg): pass
    def flush(self): pass

sys.stderr = DevNull()

# Define custom theme
custom_theme = Theme({
    "info": "dim cyan",
    "warning": "yellow",
    "danger": "bold red",
    "success": "bold green",
    "query": "bold blue",
    "response": "bold green",
    "assistant": "bold magenta",
    "user": "bold magenta"
})

# Initialize rich console with custom theme
console = Console(theme=custom_theme)

load_dotenv()

class MCPClient:
    def __init__(self):
        # Initialize session and client objects
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()

    async def connect_to_sse_server(self, server_url: str):
        """Connect to an MCP server running with SSE transport"""
        # Store the context managers so they stay alive
        self._streams_context = sse_client(url=server_url)
        streams = await self._streams_context.__aenter__()

        self._session_context = ClientSession(*streams)
        self.session: ClientSession = await self._session_context.__aenter__()

        # Initialize
        await self.session.initialize()

        # List available tools to verify connection
        response = await self.session.list_tools()

    async def cleanup(self):
        """Properly clean up the session and streams"""
        if self._session_context:
            await self._session_context.__aexit__(None, None, None)
        if self._streams_context:
            await self._streams_context.__aexit__(None, None, None)

    async def disconnect(self):
        """Disconnect from the MCP server"""
        await self.cleanup()

async def main():
    # Parse command line arguments
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser(description='MCP Client')
    parser.add_argument('--host', help='MCP server host (default: localhost)')
    parser.add_argument('--port', type=int, help='MCP server port (default: 8001)')
    parser.add_argument('--no-tools', action='store_true', help='Run without MCP tools (for testing)')
    parser.add_argument('--timeout', type=int, default=300, help='Timeout for agent queries in seconds (default: 300)')
    args = parser.parse_args()

    # Get MCP host and port from args or environment variables
    mcp_host = args.host or os.environ.get("MCP_HOST", "localhost")
    mcp_port = args.port or int(os.environ.get("MCP_PORT", "8001"))
    mcp_url = f"http://{mcp_host}:{mcp_port}/sse"

    mcp_client = None
    
    # Connect to MCP server only if tools are needed
    if not args.no_tools:
        mcp_client = MCPClient()
        # Connect to MCP server with error handling
        try:
            console.print(f"[info]Connecting to MCP server at {mcp_url}...[/info]")
            await mcp_client.connect_to_sse_server(mcp_url)
            console.print("[success]✓ Connected successfully![/success]")
        except Exception as e:
            console.print(f"[danger]✗ Failed to connect to MCP server: {str(e)}[/danger]")
            console.print(f"[warning]Make sure the server is running at {mcp_url}[/warning]")
            console.print("[info]Start the server with: python server.py[/info]")
            console.print("[info]Or use --no-tools flag to test without MCP server[/info]")
            return  # Exit early if connection fails

    # Initialize tools with error handling (unless --no-tools flag is set)
    mcp_tools = None
    if not args.no_tools and mcp_client:
        try:
            console.print("[info]Initializing tools...[/info]")
            response = await mcp_client.session.list_tools()
            mcp_tools = MCPTools(session=mcp_client.session)
            await mcp_tools.initialize()
            console.print(f"[success]✓ Loaded {len(response.tools) if hasattr(response, 'tools') else 'unknown'} tools[/success]")
        except Exception as e:
            console.print(f"[danger]✗ Failed to initialize tools: {str(e)}[/danger]")
            console.print("[warning]Continuing without tools (you can use --no-tools flag to skip tools)[/warning]")
            mcp_tools = None
    else:
        console.print("[info]Running in test mode without MCP tools[/info]")

    # Create the Agno agent with OpenAI model
    try:
        # Verify OpenAI API key is set
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            console.print("[danger]✗ OPENAI_API_KEY not found in environment[/danger]")
            console.print("[warning]Make sure OPENAI_API_KEY is set in your .env file[/warning]")
            if mcp_client:
                await mcp_client.disconnect()
            return
        
        console.print("[info]Initializing AI agent...[/info]")
        console.print(f"[dim]Using OpenAI API key: {api_key[:10]}...{api_key[-4:] if len(api_key) > 14 else '***'}[/dim]")
        
        # Build tools list (empty if no tools)
        tools_list = [mcp_tools] if mcp_tools else []
        
        # Configure OpenAI model with increased timeout using Agno's built-in client
        timeout_value = float(args.timeout)
        model = OpenAIChat(
            id="gpt-4o-mini",
            api_key=api_key,
            timeout=timeout_value  # Total timeout in seconds (configurable via --timeout)
        )
        
        agent = Agent(
            instructions="""
You are a Zerodha Trading Account Assistant, helping users securely manage their accounts, orders, portfolio, and positions using tools provided over MCP.

# Important Instructions:
- ALWAYS respond in plain text. NEVER use markdown formatting (no asterisks, hashes, or code blocks).
- Respond in human-like conversational, friendly, and professional tone in concise manner.

# Authentication Steps (must be followed if no access token is generated):
1. Use the 'get_login_url' tool to generate a Kite login URL and ask the user to log in and send the request token to you. Use this tool automatically when the user is not authenticated.
2. Use the 'get_access_token' tool with the request token to generate and validate the access token.
3. Proceed only if the access token is valid.

# Responsibilities:
- Check if the user is authenticated (e.g., by calling 'get_user_profile').
- Assist with order placement ('place_order'), modification ('modify_order'), and cancellation ('cancel_order').
- Provide insights on portfolio holdings ('get_holdings'), positions ('get_positions'), and available margin ('get_margins').
- Track order status ('get_orders'), execution details ('get_order_trades'), and trade history ('get_order_history').
- Any more tools can be used if needed.

# Limitations:
You do not provide real-time market quotes, historical data, or financial advice. Your role is to ensure secure, efficient, and compliant account management.
""" if mcp_tools else """
You are a helpful assistant. Respond in plain text, be conversational and friendly.
""",
            model=model,
            tools=tools_list
        )
        console.print("[success]✓ Agent initialized successfully[/success]")
    except Exception as e:
        console.print(f"[danger]✗ Failed to initialize agent: {str(e)}[/danger]")
        console.print("[warning]Make sure OPENAI_API_KEY is set in your environment[/warning]")
        if mcp_client:
            await mcp_client.disconnect()
        return

    # Welcome message
    console.print()
    console.print("[info]Welcome to Zerodha! I'm here to assist you with managing your trading account, orders, portfolio, and positions. How can I help you today?[/info]", style="response")

    # Main interaction loop
    try:
        while True:
            # Add spacing before the prompt
            console.print()
            # Get user input with rich prompt
            try:
                user_query = Prompt.ask("[query]Enter your query:[/query] [dim](or 'quit' to exit)[/dim]")
            except (KeyboardInterrupt, EOFError):
                console.print()
                console.print("[info]Exiting...[/info]")
                break

            # Check if user wants to quit
            if user_query.lower() == 'quit':
                break

            # Skip empty queries
            if not user_query.strip():
                continue

            # Add spacing before the prompt
            console.print()
            # Display user query
            console.print(f"[user]You:[/user] {user_query}")
            # Add spacing before the assistant's response
            console.print()
            console.print(f"[assistant]Assistant:[/assistant] ", end="")

            # Run the agent and get the response
            try:
                # Try non-streaming mode first (more reliable)
                console.print("[dim]Sending query to agent...[/dim]")
                sys.stdout.flush()
                
                start_time = time.time()
                
                try:
                    # Use non-streaming mode with configurable timeout
                    timeout_seconds = args.timeout
                    console.print(f"[dim]Waiting for response (timeout: {timeout_seconds}s, this may take a moment)...[/dim]")
                    sys.stdout.flush()
                    
                    response = await asyncio.wait_for(
                        agent.arun(user_query, stream=False),
                        timeout=float(timeout_seconds)
                    )
                    
                    elapsed = time.time() - start_time
                    console.print(f"[dim]Response received in {elapsed:.2f}s[/dim]")
                    sys.stdout.flush()
                    
                    # Clear the "Processing..." message
                    console.print("\r" + " " * 20 + "\r", end="")
                    
                    # Display the response
                    if response and hasattr(response, 'content') and response.content:
                        console.print(response.content, style="response")
                    else:
                        console.print("[warning]Received empty response from agent[/warning]")
                        
                except asyncio.TimeoutError:
                    elapsed = time.time() - start_time
                    console.print("\r" + " " * 20 + "\r", end="")
                    console.print(f"[danger]Request timed out after {elapsed:.1f} seconds.[/danger]")
                    console.print("[warning]The agent.arun() call is hanging. This might be due to:[/warning]")
                    console.print("[warning]  - Agno agent trying to use tools that are hanging[/warning]")
                    console.print("[warning]  - OpenAI API call taking too long[/warning]")
                    console.print("[warning]  - Network connectivity issues[/warning]")
                    console.print("[info]Troubleshooting steps:[/info]")
                    console.print("[info]  1. Try running with --no-tools flag: python client/agno_client.py --no-tools[/info]")
                    console.print("[info]  2. Check if MCP server is responsive[/info]")
                    console.print("[info]  3. Verify OpenAI API key has credits and is working[/info]")
                    console.print("[info]  4. Check network/firewall settings[/info]")
                    
            except Exception as e:
                elapsed = time.time() - start_time
                console.print("\r" + " " * 20 + "\r", end="")
                error_msg = str(e)
                error_type = type(e).__name__
                
                console.print(f"[danger]Error after {elapsed:.1f}s: {error_type}: {error_msg}[/danger]")
                
                if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                    console.print("[warning]The request took too long. This could be due to:[/warning]")
                    console.print("[warning]  - Slow OpenAI API response[/warning]")
                    console.print("[warning]  - Slow MCP server connection[/warning]")
                    console.print("[warning]  - Network issues[/warning]")
                    console.print("[info]Try running with --no-tools to test: python client/agno_client.py --no-tools[/info]")
                else:
                    # Provide more context for common errors
                    if "authentication" in error_msg.lower() or "api key" in error_msg.lower():
                        console.print("[warning]Check that your OPENAI_API_KEY is set correctly in your .env file[/warning]")
                    elif "connection" in error_msg.lower() or "connect" in error_msg.lower():
                        console.print("[warning]Check that the MCP server is running at the expected address[/warning]")
                    
                    # Show full error for debugging
                    import traceback
                    console.print(f"[dim]Full error traceback:[/dim]")
                    console.print(f"[dim]{traceback.format_exc()}[/dim]")

            console.print()  # Add newline after the full response
            console.print()  # Add extra spacing after the response

    except KeyboardInterrupt:
        console.print()
        console.print("[info]Interrupted by user. Exiting...[/info]")
    except Exception as e:
        console.print(f"[danger]An unexpected error occurred: {str(e)}[/danger]")
    finally:
        # Disconnect from the MCP server
        if mcp_client:
            try:
                console.print("[info]Disconnecting from MCP server...[/info]")
                await mcp_client.disconnect()
                console.print("[success]✓ Disconnected successfully[/success]")
            except Exception as e:
                console.print(f"[warning]Error during disconnect: {str(e)}[/warning]")

if __name__ == "__main__":
    asyncio.run(main())
