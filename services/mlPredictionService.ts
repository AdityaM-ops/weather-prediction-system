export const getMLPrediction = async (inputs: {
  temperature: number;
  humidity: number;
  pressure: number;
  wind: number;
}) => {
  const response = await fetch("http://127.0.0.1:8000/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(inputs)
  });

  if (!response.ok) {
    throw new Error("Failed to get ML prediction");
  }

  return await response.json();
};
