using UnityEngine;
using SRACE.Environment;

namespace SRACE.Core
{
    public class SRACEManager : MonoBehaviour
    {
        [Header("Configuration")]
        public TextAsset roomConfigAsset;

        private RoomConfig config;
        private GameObject roomRoot;

        private FanObject[] fanObjects;
        private LightObject[] lightObjects;
        private ProjectorObject[] projectorObjects;

        private ZoneHeatmap heatmap;
        private PowerHUD powerHUD;

        public RoomConfig Config => config;
        public FanObject[] FanObjects => fanObjects;
        public LightObject[] LightObjects => lightObjects;
        public ProjectorObject[] ProjectorObjects => projectorObjects;
        public ZoneHeatmap Heatmap => heatmap;

        public bool IsReady { get; private set; }

        private void Start()
        {
            var asset = Resources.Load<TextAsset>("classroom_real");

            if (asset == null)
            {
                Debug.LogError("[SRACE-v3] Classroom configuration missing.");
                enabled = false;
                return;
            }

            config = RoomConfigLoader.LoadFromTextAsset(asset);

            if (config.NZones != 6 ||
                config.NFans != 6 ||
                config.NLights != 6 ||
                config.NProjectors != 0 ||
                Mathf.Abs(config.MaxPowerWatts - 690f) > 0.01f)
            {
                Debug.LogError("[SRACE-v3] Invalid classroom configuration.");
                enabled = false;
                return;
            }

            roomRoot = RoomBuilder.Build(config);

            SpawnFans();
            SpawnLights();
            SetupHeatmap();
            SetupCamera();
            SetupHUD();

            IsReady = true;

            config.PrintSummary();

            Debug.Log("[SRACE-v3] Digital twin initialized.");
            Debug.Log("[SRACE-v3] Python is authoritative for all physics and decisions.");
        }

        private void SpawnFans()
        {
            fanObjects = new FanObject[config.NFans];

            var root = new GameObject("Fans");
            root.transform.SetParent(roomRoot.transform, false);

            for (int i = 0; i < config.NFans; i++)
            {
                var fan = config.fans[i];

                var go = new GameObject("Fan_" + fan.id);

                go.transform.SetParent(root.transform, false);

                go.transform.localPosition = new Vector3(
                    fan.x,
                    config.ceilingHeight,
                    fan.y
                );

                var obj = go.AddComponent<FanObject>();

                obj.BuildGeometry(fan.id, config.ceilingHeight);
                obj.SetActive(false);

                fanObjects[i] = obj;
            }
        }

        private void SpawnLights()
        {
            lightObjects = new LightObject[config.NLights];

            var root = new GameObject("Lights");
            root.transform.SetParent(roomRoot.transform, false);

            for (int i = 0; i < config.NLights; i++)
            {
                var light = config.lights[i];

                var go = new GameObject("Light_" + light.id);

                go.transform.SetParent(root.transform, false);

                go.transform.localPosition = new Vector3(
                    light.x,
                    config.ceilingHeight,
                    light.y
                );

                var obj = go.AddComponent<LightObject>();

                obj.BuildGeometry(light.id, light.lumens);
                obj.SetActive(false);

                lightObjects[i] = obj;
            }

            projectorObjects = new ProjectorObject[0];
        }

        private void SetupHeatmap()
        {
            var go = new GameObject("ZoneHeatmap");

            go.transform.SetParent(roomRoot.transform, false);

            heatmap = go.AddComponent<ZoneHeatmap>();

            heatmap.Initialize(config);
        }

        private void SetupCamera()
        {
            var cam = Camera.main;

            if (cam == null)
            {
                var go = new GameObject("MainCamera");

                go.tag = "MainCamera";

                cam = go.AddComponent<Camera>();
            }

            var orbit = cam.GetComponent<ClassroomCamera>();

            if (orbit == null)
                orbit = cam.gameObject.AddComponent<ClassroomCamera>();

            orbit.FrameRoom(
                config.width,
                config.depth,
                config.ceilingHeight
            );

            cam.clearFlags = CameraClearFlags.SolidColor;

            cam.backgroundColor = new Color(
                0.12f, 0.12f, 0.16f
            );
        }

        private void SetupHUD()
        {
            var go = new GameObject("PowerHUD");

            go.transform.SetParent(roomRoot.transform, false);

            powerHUD = go.AddComponent<PowerHUD>();

            powerHUD.UpdateStats(
                0f, 690f, 100f,
                0, 0, 0,
                6, 6, 0,
                0,
                config.ambientTemp,
                config.ambientCO2,
                "Waiting for backend"
            );
        }

        public void ApplyApiState(
            int[] occupancy,
            bool[] fanStates,
            bool[] lightStates,
            bool[] projectorStates,
            bool[] coveredZones,
            float totalPowerW,
            float powerSavedPct,
            float avgTemp,
            float avgCO2,
            string solver
        )
        {
            if (!IsReady)
                return;

            if (occupancy.Length != 6 ||
                coveredZones.Length != 6 ||
                fanStates.Length != 6 ||
                lightStates.Length != 6 ||
                projectorStates.Length != 0)
            {
                throw new System.ArgumentException(
                    "Invalid backend state dimensions."
                );
            }

            int fansOn = 0;
            int lightsOn = 0;
            int people = 0;

            for (int i = 0; i < 6; i++)
            {
                fanObjects[i].SetActive(fanStates[i]);
                lightObjects[i].SetActive(lightStates[i]);

                if (fanStates[i])
                    fansOn++;

                if (lightStates[i])
                    lightsOn++;

                people += occupancy[i];
            }

            heatmap.UpdateHeatmap(
                occupancy,
                coveredZones
            );

            powerHUD.UpdateStats(
                totalPowerW,
                config.MaxPowerWatts,
                powerSavedPct,
                fansOn,
                lightsOn,
                0,
                config.NFans,
                config.NLights,
                0,
                people,
                avgTemp,
                avgCO2,
                solver
            );
        }
    }
}
