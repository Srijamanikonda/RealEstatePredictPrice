import pandas as pd
import folium
import webbrowser
import os

# --- Configuration ---
CLEANED_MAP_DATA_FILE = 'data/hyderabad_map_cleaned.csv'
MAP_OUTPUT_HTML = 'templates/price_map.html'

def generate_interactive_map():
    """Generates an interactive Folium map showing predicted prices."""
    try:
        df_map = pd.read_csv(CLEANED_MAP_DATA_FILE)
    except FileNotFoundError:
        print(f"❌ ERROR: Map data file '{CLEANED_MAP_DATA_FILE}' not found. Run model/ml_pipeline_map.py first.")
        return False
    
    if df_map.empty:
        print("❌ ERROR: Map data is empty.")
        return False

    # Initialize Folium Map (Centered on Hyderabad)
    m = folium.Map(location=[17.3850, 78.4867], zoom_start=11, tiles='CartoDB Positron')

    # Calculate price normalization for marker coloring (optional, but good for visualization)
    min_price = df_map['predicted_price'].min()
    max_price = df_map['predicted_price'].max()
    price_range = max_price - min_price

    def get_color(price):
        """Simple color scaling function: greener = lower price, redder = higher price."""
        if price_range == 0:
            return 'blue'
        # Scale price to a 0-1 range
        scale = (price - min_price) / price_range
        # Use a simple color range (e.g., green to red)
        if scale < 0.5:
            return f'#{int(255 * scale * 2):02x}{int(255 * (1 - scale * 2)):02x}00'  # Greenish
        else:
            return f'#ff{int(255 * (1 - scale)):02x}00' # Reddish

    # Add markers for each property
    for index, row in df_map.iterrows():
        # Create popup text
        popup_text = f"""
        <b>Location:</b> {row['location']}<br>
        <b>Predicted Price:</b> ₹{(row['predicted_price'] / 100000):,.2f} Lakhs<br>
        <b>Area:</b> {row['area']:.0f} sq ft
        """
        
        # Add marker to the map
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=5,
            popup=folium.Popup(popup_text, max_width=300),
            color=get_color(row['predicted_price']),
            fill=True,
            fill_color=get_color(row['predicted_price'])
        ).add_to(m)

    # Save the map to an HTML file
    m.save(MAP_OUTPUT_HTML)
    print(f"\n✅ Interactive map saved to {MAP_OUTPUT_HTML}")
    return True

if __name__ == "__main__":
    if generate_interactive_map():
        # Open the map automatically in the default web browser
        webbrowser.open_new_tab(os.path.abspath(MAP_OUTPUT_HTML))