import requests

def fetch_trials(query="aging"):
    url = "https://clinicaltrials.gov/api/v2/studies"

    params = {
        "query.cond": query,
        "pageSize": 3
    }

    res = requests.get(url, params=params)
    data = res.json()

    studies = data.get("studies", [])

    results = []

    for s in studies:
        protocol = s.get("protocolSection", {})
        id_module = protocol.get("identificationModule", {})
        status_module = protocol.get("statusModule", {})

        results.append({
            "id": id_module.get("nctId"),
            "title": id_module.get("briefTitle"),
            "status": status_module.get("overallStatus"),
            "conditions": protocol.get("conditionsModule", {}).get("conditions", [])
        })

    return results


# test
trials = fetch_trials("aging")
print(trials)