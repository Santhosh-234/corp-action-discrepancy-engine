import asyncio
import aiohttp
import json
import time
from bs4 import BeautifulSoup

HEADERS = {'User-Agent': 'DataGovernanceProject santhosh.v@college.edu'}

# Expand this list significantly to mimic real-world scale
# In a real 500k/mo system, you'd pull this from a database of all listed tickers
CIKS = [
    "320193", "789019", "1318605", "1045810", "1326801", 
    "1018724", "1067983", "796343", "1350653", "1101239",
    "20040", "50863", "80424", "93410", "101829", "104169"
]

async def fetch_filing_text(session, cik, semaphore):
    url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
    async with semaphore:
        try:
            async with session.get(url, headers=HEADERS) as response:
                if response.status != 200: return None
                data = await response.json()
                recent = data['filings']['recent']
                results = []
                
                # Fetch up to 10 filings per company to increase dataset size
                for i in range(min(10, len(recent['accessionNumber']))):
                    accession = recent['accessionNumber'][i].replace('-', '')
                    primary_doc = recent['primaryDocument'][i]
                    doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{primary_doc}"
                    
                    await asyncio.sleep(0.1) # SEC limit is 10/sec
                    
                    async with session.get(doc_url, headers=HEADERS) as doc_res:
                        if doc_res.status == 200:
                            # FIX: Use 'latin-1' or 'replace' to avoid UnicodeDecodeError
                            content_bytes = await doc_res.read()
                            html = content_bytes.decode('utf-8', errors='replace')
                            
                            soup = BeautifulSoup(html, 'html.parser')
                            text = ' '.join(soup.get_text(separator=' ').split())
                            results.append({
                                "cik": cik,
                                "type": recent['form'][i],
                                "text": text[:30000] # Increased chunk size for more noise
                            })
                return results
        except Exception as e:
            print(f"Error fetching CIK {cik}: {e}")
            return None

async def run_harvester():
    print(f"--- INITIATING MASSIVE HARVEST: {len(CIKS)} Tickers ---")
    # Semaphore prevents overwhelming the system and respects SEC limits
    sem = asyncio.Semaphore(5) 
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_filing_text(session, cik, sem) for cik in CIKS]
        all_results = await asyncio.gather(*tasks)
        
        flattened = [item for sublist in all_results if sublist for item in sublist]
        with open("real_bulk_sec_data.json", "w", encoding='utf-8') as f:
            json.dump(flattened, f, indent=4)
        
    print(f"--- HARVEST COMPLETE: Ingested {len(flattened)} documents ---")

if __name__ == "__main__":
    asyncio.run(run_harvester())