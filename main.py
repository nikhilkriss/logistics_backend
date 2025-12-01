import random
import time
from datetime import datetime
import joblib
import pandas as pd
import os
from supabase import create_client, Client

model = joblib.load("models/xgboost_model.pkl")
label_encoder = joblib.load("models/repair_label_encoder.pkl")

# --- Supabase Configuration ---
# It's recommended to use environment variables for these
SUPABASE_URL = "https://wdtpuocivgaduwlebuqf.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6IndkdHB1b2NpdmdhZHV3bGVidXFmIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NjQzMTMxMDksImV4cCI6MjA3OTg4OTEwOX0.SwbnlGWA3iYAM98SauNKoYyHem3xx6pMJmcz1tlTfo8"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
# -----------------------------

class TelemetrySimulator:
    def __init__(self, vehicle_id):
        self.vehicle_id = vehicle_id

        # Start values set inside the normal/healthy ranges
        self.engine_temp_c = random.uniform(88, 98)            # normal engine temp
        self.oil_level_pct = random.uniform(10, 15)            # good oil level
        self.battery_health_pct = random.uniform(85, 100)      # good battery
        self.brake_pad_wear_pct = random.uniform(15, 30)       # low wear
        self.coolant_level_pct = random.uniform(60, 80)        # healthy coolant
        self.vibration_level_mm_s = random.uniform(1.5, 2.5)   # normal vibration


    def generate_data(self):

        # 90% of the time → small realistic fluctuations
        # 10% → occasional spikes causing problems
        def occasional_spike(prob=0.1, low=0, high=1):
            return random.uniform(low, high) if random.random() < prob else 0

        # ENGINE TEMPERATURE
        self.engine_temp_c += random.uniform(-1, 2) + occasional_spike(0.07, 5, 12)

        # OIL LEVEL
        self.oil_level_pct -= random.uniform(0.05, 0.2) + occasional_spike(0.05, 1, 3)

        # BATTERY HEALTH
        self.battery_health_pct -= random.uniform(0.01, 0.05)

        # BRAKE PAD WEAR
        self.brake_pad_wear_pct += random.uniform(0.1, 0.4) + occasional_spike(0.04, 2, 5)

        # COOLANT LEVEL
        self.coolant_level_pct -= random.uniform(0.02, 0.08) + occasional_spike(0.05, 2, 5)

        # VIBRATION
        self.vibration_level_mm_s += random.uniform(-0.1, 0.2) + occasional_spike(0.05, 1, 3)

        # Clamp values to realistic boundaries
        self.engine_temp_c = max(70, min(self.engine_temp_c, 130))
        self.oil_level_pct = max(0, min(self.oil_level_pct, 100))
        self.battery_health_pct = max(0, min(self.battery_health_pct, 100))
        self.brake_pad_wear_pct = max(0, min(self.brake_pad_wear_pct, 100))
        self.coolant_level_pct = max(0, min(self.coolant_level_pct, 100))
        self.vibration_level_mm_s = max(0.5, min(self.vibration_level_mm_s, 10))

        return {
            "vehicle_id": self.vehicle_id,
            
            "engine_temp_c": round(self.engine_temp_c, 2),
            "oil_level_pct": round(self.oil_level_pct, 2),
            "battery_health_pct": round(self.battery_health_pct, 2),
            "brake_pad_wear_pct": round(self.brake_pad_wear_pct, 2),
            "coolant_level_pct": round(self.coolant_level_pct, 2),
            "vibration_level_mm_s": round(self.vibration_level_mm_s, 2)
        }

        
    

if __name__ == "__main__":
    
    def predict(data: dict):
        print(data)
        df = pd.DataFrame([data])

        # convert any strings → numeric codes
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].astype("category").cat.codes

        encoded = model.predict(df)[0]
        repair_type = label_encoder.inverse_transform([encoded])[0]

        return {"predicted_repair_type": repair_type}
    
    for i in range(10):
        vehicles = {
            "TRUCK_1": "KA 09 MC 1283",
            "TRUCK_2": "KA 01 AB 4521",
            "TRUCK_3": "KA 05 MJ 9932",
            "TRUCK_4": "KA 03 HG 6720",
            "TRUCK_5": "KA 07 CN 2844",
            "TRUCK_6": "KA 02 DK 5578",
            "TRUCK_7": "KA 06 LP 9103",
            "TRUCK_8": "KA 04 TR 7631",
            "TRUCK_9": "KA 08 QW 3312",
            "TRUCK_10": "KA 11 ZX 8456"
        }
        vehicle_number=vehicles.get("TRUCK_"+ str(i))
        sim = TelemetrySimulator(vehicle_number)
        
    
        input_to_model=sim.generate_data()
        
        res=predict(input_to_model)
        
        if res["predicted_repair_type"] != 'No repair required':
            print(f"Repair required: {res['predicted_repair_type']}. Posting to Supabase...")
            data = {
                "vehicle_id": vehicle_number,
                "Engine Service": False,
                "Oil change": False,
                "Full Service": False,
                "Brake pad service": False
                }
            data[res["predicted_repair_type"]]=True
            try:
                response = supabase.table("repairs").insert(data).execute()
                print("Insert Response:", response)
            except Exception as e:
                print(f"Error inserting data into Supabase: {e}")
        
        time.sleep(1)
