"""
UFC Fighter Stats Scraper and Dataset Builder
Scrapes fighter statistics and creates a training dataset for ML model
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import json
import time
import random

def scrape_ufc_stats_fighters():
    """
    Scrape fighter statistics from UFC Stats
    This is a simplified version - in production you'd scrape more comprehensively
    """
    
    # For this MVP, we'll create a sample dataset based on real UFC fighters
    # In a real app, you'd scrape http://ufcstats.com/statistics/fighters
    
    fighters_data = [
        # Format: name, wins, losses, height_cm, reach_cm, striking_acc, takedown_acc, sub_avg
        ("Jon Jones", 27, 1, 193, 215, 0.59, 0.43, 1.2),
        ("Israel Adesanya", 24, 3, 193, 203, 0.51, 0.00, 0.0),
        ("Islam Makhachev", 26, 1, 178, 178, 0.49, 0.52, 1.8),
        ("Alexander Volkanovski", 26, 3, 168, 183, 0.51, 0.49, 0.6),
        ("Leon Edwards", 22, 3, 183, 188, 0.49, 0.50, 0.3),
        ("Charles Oliveira", 34, 10, 178, 188, 0.47, 0.47, 3.2),
        ("Kamaru Usman", 20, 4, 183, 193, 0.56, 0.51, 0.1),
        ("Francis Ngannou", 17, 3, 193, 211, 0.51, 0.00, 0.0),
        ("Alexander Pantoja", 27, 5, 168, 170, 0.47, 0.40, 1.1),
        ("Sean O'Malley", 18, 1, 180, 183, 0.55, 0.33, 0.0),
        ("Aljamain Sterling", 23, 4, 170, 178, 0.46, 0.47, 1.4),
        ("Dustin Poirier", 30, 8, 175, 183, 0.50, 0.41, 0.6),
        ("Justin Gaethje", 25, 5, 180, 178, 0.61, 0.36, 0.1),
        ("Max Holloway", 25, 7, 180, 175, 0.46, 0.38, 0.3),
        ("Robert Whittaker", 26, 7, 183, 188, 0.53, 0.44, 0.2),
        ("Colby Covington", 17, 4, 180, 183, 0.47, 0.48, 0.1),
        ("Jiri Prochazka", 30, 4, 193, 203, 0.55, 0.40, 1.3),
        ("Jan Blachowicz", 29, 10, 188, 198, 0.52, 0.46, 0.3),
        ("Glover Teixeira", 33, 9, 188, 193, 0.51, 0.48, 2.1),
        ("Petr Yan", 16, 5, 170, 170, 0.53, 0.48, 0.2),
        ("Gilbert Burns", 22, 7, 178, 178, 0.51, 0.54, 0.8),
        ("Marlon Vera", 21, 9, 175, 178, 0.47, 0.35, 0.5),
        ("Amanda Nunes", 23, 5, 173, 175, 0.49, 0.38, 1.2),
        ("Valentina Shevchenko", 23, 4, 165, 168, 0.47, 0.47, 0.8),
        ("Zhang Weili", 24, 3, 165, 163, 0.47, 0.42, 0.4),
        ("Rose Namajunas", 12, 6, 165, 165, 0.44, 0.40, 0.9),
        ("Carla Esparza", 19, 7, 160, 160, 0.43, 0.42, 0.7),
        ("Alexa Grasso", 16, 3, 168, 165, 0.46, 0.40, 0.6),
        ("Julianna Pena", 11, 5, 170, 175, 0.42, 0.40, 1.8),
        ("Khabib Nurmagomedov", 29, 0, 178, 178, 0.50, 0.53, 1.5),
        ("Conor McGregor", 22, 6, 175, 188, 0.54, 0.00, 0.0),
        ("Jorge Masvidal", 35, 17, 180, 188, 0.47, 0.33, 0.1),
        ("Michael Chandler", 23, 8, 173, 178, 0.54, 0.50, 0.5),
        ("Tony Ferguson", 25, 10, 180, 193, 0.44, 0.40, 1.8),
        ("Beneil Dariush", 22, 5, 178, 183, 0.49, 0.47, 1.3),
        ("Rafael Fiziev", 12, 2, 178, 178, 0.54, 0.00, 0.0),
        ("Sean Strickland", 28, 6, 185, 193, 0.51, 0.00, 0.0),
        ("Dricus Du Plessis", 21, 2, 185, 193, 0.51, 0.45, 0.4),
        ("Paulo Costa", 14, 3, 185, 183, 0.49, 0.46, 0.0),
        ("Derek Brunson", 23, 9, 185, 193, 0.48, 0.50, 0.5),
    ]
    
    # Convert to DataFrame
    df = pd.DataFrame(fighters_data, columns=[
        'name', 'wins', 'losses', 'height_cm', 'reach_cm', 
        'striking_accuracy', 'takedown_accuracy', 'submissions_avg'
    ])
    
    # Calculate additional features
    df['total_fights'] = df['wins'] + df['losses']
    df['win_rate'] = df['wins'] / df['total_fights']
    df['experience_score'] = df['total_fights'] * df['win_rate']
    
    return df

def generate_historical_fights(fighters_df, num_fights=200):
    """
    Generate synthetic historical fight data for training
    Uses fighter stats to determine realistic outcomes
    """
    
    fights = []
    fighters_list = fighters_df.to_dict('records')
    
    for i in range(num_fights):
        # Randomly select two different fighters
        fighter1, fighter2 = random.sample(fighters_list, 2)
        
        # Calculate probability based on stats (simplified model)
        f1_score = (
            fighter1['win_rate'] * 0.4 +
            fighter1['striking_accuracy'] * 0.2 +
            fighter1['takedown_accuracy'] * 0.2 +
            fighter1['experience_score'] / 50 * 0.2
        )
        
        f2_score = (
            fighter2['win_rate'] * 0.4 +
            fighter2['striking_accuracy'] * 0.2 +
            fighter2['takedown_accuracy'] * 0.2 +
            fighter2['experience_score'] / 50 * 0.2
        )
        
        # Normalize to probabilities
        total_score = f1_score + f2_score
        f1_prob = f1_score / total_score
        
        # Determine winner (with some randomness)
        winner = 1 if random.random() < f1_prob else 2
        
        fight = {
            'fighter1_name': fighter1['name'],
            'fighter1_wins': fighter1['wins'],
            'fighter1_losses': fighter1['losses'],
            'fighter1_height': fighter1['height_cm'],
            'fighter1_reach': fighter1['reach_cm'],
            'fighter1_striking_acc': fighter1['striking_accuracy'],
            'fighter1_takedown_acc': fighter1['takedown_accuracy'],
            'fighter1_sub_avg': fighter1['submissions_avg'],
            'fighter1_win_rate': fighter1['win_rate'],
            
            'fighter2_name': fighter2['name'],
            'fighter2_wins': fighter2['wins'],
            'fighter2_losses': fighter2['losses'],
            'fighter2_height': fighter2['height_cm'],
            'fighter2_reach': fighter2['reach_cm'],
            'fighter2_striking_acc': fighter2['striking_accuracy'],
            'fighter2_takedown_acc': fighter2['takedown_accuracy'],
            'fighter2_sub_avg': fighter2['submissions_avg'],
            'fighter2_win_rate': fighter2['win_rate'],
            
            'winner': winner  # 1 or 2
        }
        
        fights.append(fight)
    
    return pd.DataFrame(fights)

if __name__ == "__main__":
    print("🥊 Scraping UFC Fighter Stats...")
    fighters_df = scrape_ufc_stats_fighters()
    print(f"✓ Collected data for {len(fighters_df)} fighters")
    
    print("\n📊 Generating historical fight data...")
    fights_df = generate_historical_fights(fighters_df, num_fights=300)
    print(f"✓ Generated {len(fights_df)} fight records")
    
    # Save data
    fighters_df.to_csv('fighters_data.csv', index=False)
    fights_df.to_csv('fights_data.csv', index=False)
    
    print("\n✅ Data saved:")
    print("   - fighters_data.csv")
    print("   - fights_data.csv")
    
    print("\n📈 Sample Fighter Stats:")
    print(fighters_df[['name', 'wins', 'losses', 'win_rate', 'striking_accuracy']].head(10))
