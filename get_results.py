import argparse
import pandas as pd


def compute_metrics(input_path: str) -> pd.DataFrame:
    # Load the CSV data into a pandas DataFrame
    data = pd.read_csv(input_path)

    # Round the Distortion column to the nearest integer
    data['Distortion'] = data['Distortion'].round()

    # Sort data by Distortion and ID
    data = data.sort_values(by=['Distortion', 'ID'])

    # Initialize a dictionary to store the maximum certified radius for each sample
    max_radius_dict = {}

    # Iterate over each row in the DataFrame
    for index, row in data.iterrows():
        id = row['ID']
        distortion = row['Distortion']
        radius = row['Spoofing Radius']

        # Update the maximum certified radius for the current sample
        if id not in max_radius_dict:
            max_radius_dict[id] = {}
        if distortion not in max_radius_dict[id]:
            max_radius_dict[id][distortion] = radius
        else:
            max_radius_dict[id][distortion] = max(max_radius_dict[id][distortion], radius)

        # Propagate the maximum certified radius to higher distortion levels
        for higher_distortion in range(int(distortion) + 1, 11):
            if higher_distortion not in max_radius_dict[id]:
                max_radius_dict[id][higher_distortion] = max_radius_dict[id][distortion]
            else:
                max_radius_dict[id][higher_distortion] = max(max_radius_dict[id][higher_distortion], max_radius_dict[id][distortion])

    # Create a DataFrame to store the maximum certified radius for each sample and distortion level
    max_radius_data = []
    for id, distortion_dict in max_radius_dict.items():
        for distortion, radius in distortion_dict.items():
            max_radius_data.append({'ID': id, 'Distortion': distortion, 'Max Certified Radius': radius})

    max_radius_df = pd.DataFrame(max_radius_data)

    # Merge the original data with the max_radius_df to get the maximum certified radius for each sample
    merged_data = pd.merge(data, max_radius_df, on=['ID', 'Distortion'], how='left')

    # Compute fooling rate and average radius for each distortion level
    results = merged_data.groupby('Distortion').apply(lambda df: pd.Series({
        'Fooling Rate': (df['Ground Truth'] != df['Prediction']).mean(),
        # 'Average Radius': df[df['Prediction'] != -1]['Max Certified Radius'].mean()  # Exclude -1 predictions for radius
        'Average Radius': df['Max Certified Radius'].mean() # Doesn't exclude -1 (get rad=0)
    }))

    print(results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Compute average accuracy and radius for each distortion level.")
    parser.add_argument('--input_path', type=str, required=True, help="Path to the input CSV file.")
    parser.add_argument('--output_path', type=str, default='results.csv', help="Path to the output CSV file")
    args = parser.parse_args()

    results = compute_metrics(args.input_path)
    results.to_csv(args.output_path)

if __name__ == "__main__":
    main()