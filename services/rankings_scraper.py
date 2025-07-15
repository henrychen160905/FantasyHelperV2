from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import time

def scrape_top200_player_names():
    # Setup headless Chrome
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--no-sandbox")

    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)
    driver.get("https://hashtagbasketball.com/fantasy-basketball-rankings?src=2024-regular")

    time.sleep(5)  # Wait for JS to load content

    soup = BeautifulSoup(driver.page_source, "html.parser")
    driver.quit()

    player_names = []
    rows = soup.find_all("tr")

    for row in rows:
        cols = row.find_all("td")
        if not cols or len(cols) < 2:
            continue

        name = cols[1].get_text(strip=True)
        if not name or not any(c.isalpha() for c in name.split()[0]):
            continue
        if name.upper() == "PLAYER" or name.lower().startswith("x "):
            continue

        player_names.append(name)

        if len(player_names) >= 200:
            break

    if len(player_names) != 200:
        print(f"[WARN] Only {len(player_names)} player names scraped (expected 200).")
    else:
        print("[INFO] Successfully scraped 200 player names.")
    with open("debug_scraped_players.txt", "w") as f:
        for name in player_names:
            f.write(name + "\n")
    return player_names