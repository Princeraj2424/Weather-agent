import json
import requests
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key = os.getenv("GROQ_API_KEY"),
    base_url = "https://api.groq.com/openai/v1"
)

def get_weather(city):
    """Get current weather for a city using Open-Meteo API"""
    print(f"🔧 Tool called: get_weather({city})")
    try:
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
        geo_response = requests.get(geo_url, timeout=10)
        
        if geo_response.status_code != 200:
            return f"Could not find city: {city}"
        
        geo_data = geo_response.json()
        if not geo_data.get("results"):
            return f"City not found: {city}"
        
        lat = geo_data["results"][0]["latitude"]
        lon = geo_data["results"][0]["longitude"]
        city_name = geo_data["results"][0]["name"]
        
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,weather_code"
        weather_response = requests.get(weather_url, timeout=10)
        
        if weather_response.status_code == 200:
            data = weather_response.json()
            temp = data["current"]["temperature_2m"]
            code = data["current"]["weather_code"]
            weather_desc = {
                0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
                45: "Foggy", 48: "Foggy", 51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
                61: "Light rain", 63: "Rain", 65: "Heavy rain", 71: "Light snow", 73: "Snow",
                75: "Heavy snow", 80: "Rain showers", 81: "Rain showers", 82: "Heavy rain showers",
                95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail"
            }.get(code, "Unknown")
            return f"{city_name}: {temp}°C, {weather_desc}"
        else:
            return "Unable to get weather data"
    except requests.exceptions.Timeout:
        return "Weather service timed out. Try again."
    except Exception as e:
        return f"Error: {str(e)}"

SYSTEM_PROMPT = """
You are a weather assistant.

You work in 4 steps:
1. PLAN - Understand what user wants
2. ACTION - Call a tool to get data
3. OBSERVE - Look at the result
4. RESPOND - Give final answer

Available tools:
- get_weather(city) - Gets current weather for a city

Example:
User: "What is weather in Delhi?"

{"step": "plan", "thought": "User wants weather in Delhi"}
{"step": "action", "tool": "get_weather", "input": "Delhi"}
{"step": "observe", "result": "25°C, Sunny"}
{"step": "response", "answer": "Delhi is 25°C and sunny"}

Rules:
- Do ONE step at a time
- Always use JSON format
"""

available_tools = {"get_weather": get_weather}

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

user_query = input('> ')
messages.append({"role": "user", "content": user_query})

while True:
    response = client.chat.completions.create(
        model = "llama-3.1-8b-instant",
        response_format = {"type": "json_object"},
        messages = messages
    )
    
    parsed_output = json.loads(response.choices[0].message.content)
    messages.append({"role": "assistant", "content": json.dumps(parsed_output)})
    step = parsed_output.get("step")

    if step == "plan":
        print(f"🤖 {parsed_output.get('thought')}")
        continue

    if step == "action":
        tool_name = parsed_output.get("tool")
        tool_input = parsed_output.get("input")
        if tool_name in available_tools:
            output = available_tools[tool_name](tool_input)
            messages.append({"role": "user", "content": json.dumps({"step": "observe", "result": output})})
        else:
            print(f"❌ Tool not found: {tool_name}")
        continue

    if step == "response":
        print(f"✅ {parsed_output.get('answer')}")
        break
