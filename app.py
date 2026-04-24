import math

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


ROUGHNESS_BY_MATERIAL = {
    "Carbon Steel (new)": 0.000045,
    "Carbon Steel (old)": 0.00015,
    "Stainless Steel": 0.000015,
    "PVC": 0.0000015,
    "Concrete": 0.0003,
}

PRESSURE_UNITS = {
    "kPa": {
        "factor": 1 / 1000,
        "high_drop_limit": 50,
    },
    "kg/cm2": {
        "factor": 1 / 98066.5,
        "high_drop_limit": 50 / 98.0665,
    },
}

PIPE_SCHEDULES = {
    '1/2"': {"od_in": 0.840, "wall_in": {"Sch 10": 0.083, "Sch 40": 0.109, "Sch 80": 0.147}},
    '3/4"': {"od_in": 1.050, "wall_in": {"Sch 10": 0.083, "Sch 40": 0.113, "Sch 80": 0.154}},
    '1"': {"od_in": 1.315, "wall_in": {"Sch 10": 0.109, "Sch 40": 0.133, "Sch 80": 0.179}},
    '1 1/2"': {"od_in": 1.900, "wall_in": {"Sch 10": 0.109, "Sch 40": 0.145, "Sch 80": 0.200}},
    '2"': {"od_in": 2.375, "wall_in": {"Sch 10": 0.109, "Sch 40": 0.154, "Sch 80": 0.218}},
    '3"': {"od_in": 3.500, "wall_in": {"Sch 10": 0.120, "Sch 40": 0.216, "Sch 80": 0.300}},
    '4"': {"od_in": 4.500, "wall_in": {"Sch 10": 0.120, "Sch 40": 0.237, "Sch 80": 0.337}},
    '6"': {"od_in": 6.625, "wall_in": {"Sch 10": 0.134, "Sch 40": 0.280, "Sch 80": 0.432}},
    '8"': {"od_in": 8.625, "wall_in": {"Sch 10": 0.148, "Sch 40": 0.322, "Sch 80": 0.500}},
    '10"': {"od_in": 10.750, "wall_in": {"Sch 10": 0.165, "Sch 40": 0.365, "Sch 80": 0.594}},
    '12"': {"od_in": 12.750, "wall_in": {"Sch 10": 0.180, "Sch 40": 0.406, "Sch 80": 0.688}},
    '14"': {"od_in": 14.000, "wall_in": {"Sch 10": 0.188, "Sch 40": 0.438, "Sch 80": 0.750}},
    '16"': {"od_in": 16.000, "wall_in": {"Sch 10": 0.188, "Sch 40": 0.500, "Sch 80": 0.844}},
    '18"': {"od_in": 18.000, "wall_in": {"Sch 10": 0.188, "Sch 40": 0.562, "Sch 80": 0.938}},
    '20"': {"od_in": 20.000, "wall_in": {"Sch 10": 0.218, "Sch 40": 0.594, "Sch 80": 1.031}},
    '24"': {"od_in": 24.000, "wall_in": {"Sch 10": 0.250, "Sch 40": 0.688, "Sch 80": 1.219}},
}

FITTING_K_FACTORS = {
    "Tee, Flanged, Dividing Line Flow": 0.20,
    "Tee, Threaded, Dividing Line Flow": 0.90,
    "Tee, Flanged, Dividing Branched Flow": 1.00,
    "Tee, Threaded, Dividing Branched Flow": 2.00,
    "Union, Threaded": 0.08,
    "Elbow, Flanged Regular 90": 0.30,
    "Elbow, Threaded Regular 90": 1.50,
    "Elbow, Threaded Regular 45": 0.40,
    "Elbow, Flanged Long Radius 90": 0.20,
    "Elbow, Threaded Long Radius 90": 0.70,
    "Elbow, Flanged Long Radius 45": 0.20,
    "Return Bend, Flanged 180": 0.20,
    "Return Bend, Threaded 180": 1.50,
    "Globe Valve, Fully Open": 10.00,
    "Angle Valve, Fully Open": 5.00,
    "Gate Valve, Fully Open": 0.15,
    "Gate Valve, 1/4 Closed": 0.26,
    "Gate Valve, 1/2 Closed": 2.10,
    "Gate Valve, 3/4 Closed": 17.00,
    "Swing Check Valve, Forward Flow": 2.00,
    "Ball Valve, Fully Open": 0.05,
    "Ball Valve, 1/3 Closed": 5.50,
    "Ball Valve, 2/3 Closed": 210.00,
    "Diaphragm Valve, Open": 2.30,
    "Diaphragm Valve, Half Open": 4.30,
    "Diaphragm Valve, 1/4 Open": 21.00,
    "Water meter": 7.00,
    "Strainer": 2.00,
    "Flexible joint": 0.30,
    "Reducer": 0.20,
    "Entrance sharp": 0.50,
    "Exit": 1.00,
}


def velocity(flowrate_m3h, diameter_m):
    flowrate_m3s = flowrate_m3h / 3600
    area = math.pi * (diameter_m / 2) ** 2
    return flowrate_m3s / area


def reynolds(density, v, diameter_m, viscosity):
    return density * v * diameter_m / viscosity


def friction_factor(reynolds_number, diameter_m, roughness_m):
    if reynolds_number <= 0:
        raise ValueError("Reynolds number must be greater than zero.")

    if reynolds_number < 2000:
        return 64 / reynolds_number

    f = 0.02
    for _ in range(50):
        f_new = 1 / (
            -2
            * math.log10(
                (roughness_m / (3.7 * diameter_m))
                + (2.51 / (reynolds_number * math.sqrt(f)))
            )
        ) ** 2

        if abs(f - f_new) < 1e-6:
            return f_new

        f = f_new

    return f


def pressure_drop(f, length_m, diameter_m, density, v):
    return f * (length_m / diameter_m) * (density * v**2 / 2)


def minor_pressure_drop(total_k, density, v):
    return total_k * (density * v**2 / 2)


def elevation_pressure_drop(density, elevation_delta_m):
    return density * 9.80665 * elevation_delta_m


def internal_diameter_m(pipe_size, schedule):
    pipe_data = PIPE_SCHEDULES[pipe_size]
    id_in = pipe_data["od_in"] - (2 * pipe_data["wall_in"][schedule])
    return id_in * 0.0254


def convert_pressure_drop(pressure_drop_pa, unit):
    return pressure_drop_pa * PRESSURE_UNITS[unit]["factor"]


def flow_regime(reynolds_number):
    if reynolds_number < 2000:
        return "Laminar"
    if reynolds_number < 4000:
        return "Transitional"
    return "Turbulent"


def calculate_pipe_flow(flowrate, diameter, length, density, viscosity, roughness):
    v = velocity(flowrate, diameter)
    re = reynolds(density, v, diameter, viscosity)
    f = friction_factor(re, diameter, roughness)
    dp = pressure_drop(f, length, diameter, density, v)
    return v, re, f, dp


def fitting_summary(fittings_df):
    fittings_df = fittings_df.copy()
    fittings_df["Qty"] = pd.to_numeric(fittings_df["Qty"], errors="coerce").fillna(0)
    valid_fittings = fittings_df[(fittings_df["Qty"] > 0) & fittings_df["Fitting"].notna()].copy()
    valid_fittings["K"] = valid_fittings["Fitting"].map(FITTING_K_FACTORS)
    valid_fittings["Total K"] = valid_fittings["K"] * valid_fittings["Qty"]
    return valid_fittings, valid_fittings["Total K"].sum()


st.set_page_config(page_title="Hydraulic Calculation Agent", layout="centered")

st.title("💧 Hydraulic Calculation Agent")
st.caption("Pipe Flow Calculator + System Curve + Insight")

pipe_tab, npsh_tab = st.tabs(["💦 Pressure Drop", "⚙️ NPSH"])

with pipe_tab:
    st.subheader("⚙️ Data Proses")
    
    flowrate = st.number_input("🌊 Flowrate (m3/h)", min_value=0.0, value=300.0, step=10.0)
    pressure_unit = st.selectbox("📏 Unit Pressure Drop", list(PRESSURE_UNITS))
    pipe_size = st.selectbox("🔘 Diameter Pipa (NPS)", list(PIPE_SCHEDULES), index=8)
    schedule = st.selectbox("🧱 Schedule Piping", list(PIPE_SCHEDULES[pipe_size]["wall_in"]), index=1)
    length = st.number_input("📐 Panjang Pipa (meter)", min_value=0.0, value=100.0, step=1.0)
    elevation_delta = st.number_input(
        "⛰️ Delta Elevation outlet - inlet (meter)",
        value=0.0,
        step=1.0,
        help="Nilai positif berarti outlet lebih tinggi dari inlet dan menambah static head.",
    )
    
    diameter = internal_diameter_m(pipe_size, schedule)
    pipe_data = PIPE_SCHEDULES[pipe_size]
    outer_diameter_m = pipe_data["od_in"] * 0.0254
    wall_thickness_m = pipe_data["wall_in"][schedule] * 0.0254
    
    st.write(
        f"OD: {outer_diameter_m:.4f} m | Wall Thickness: {wall_thickness_m:.4f} m | "
        f"ID untuk kalkulasi: {diameter:.4f} m"
    )
    
    st.subheader("🧪 Fluid Properties")
    
    density = st.number_input("⚖️ Density (kg/m3)", min_value=0.0, value=1000.0, step=10.0)
    viscosity = st.number_input("🧴 Viscosity (Pa.s)", min_value=0.0, value=0.001, format="%.6f")
    
    st.subheader("🔩 Pipe Properties")
    
    material = st.selectbox("🏭 Material Pipa", list(ROUGHNESS_BY_MATERIAL))
    roughness = ROUGHNESS_BY_MATERIAL[material]
    st.write(f"Absolute Roughness ε: {roughness:g} m")
    
    st.subheader("🧩 Minor Losses")
    st.caption("Tambahkan fitting/elbow sesuai kebutuhan. K-factor akan dihitung otomatis dari jenis fitting dan jumlahnya.")
    
    default_fittings = pd.DataFrame(
        [
            {"Fitting": "Elbow, Flanged Regular 90", "Qty": 0},
            {"Fitting": "Gate Valve, Fully Open", "Qty": 0},
        ]
    )
    
    fittings_input = st.data_editor(
        default_fittings,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Fitting": st.column_config.SelectboxColumn(
                "🔧 Type of Component or Fitting",
                options=list(FITTING_K_FACTORS),
                required=True,
            ),
            "Qty": st.column_config.NumberColumn(
                "🔢 Jumlah",
                min_value=0,
                step=1,
                required=True,
            ),
        },
        hide_index=True,
    )
    
    preview_fittings_df, preview_total_k = fitting_summary(fittings_input)
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Σ K Minor Loss", f"{preview_total_k:.2f}")
    metric_col2.metric("Active Fitting Rows", f"{len(preview_fittings_df)}")
    
    with st.expander("📚 Lihat daftar fitting dan K-factor referensi"):
        fitting_reference = pd.DataFrame(
            {
                "Type of Component or Fitting": list(FITTING_K_FACTORS),
                "K Factor": list(FITTING_K_FACTORS.values()),
            }
        )
        st.dataframe(fitting_reference, use_container_width=True, hide_index=True)
    
    submitted = st.button("Hitung", type="primary")
    
    if submitted:
        invalid_inputs = {
            "flowrate": flowrate <= 0,
            "diameter": diameter <= 0,
            "length": length < 0,
            "density": density <= 0,
            "viscosity": viscosity <= 0,
        }
    
        if any(invalid_inputs.values()):
            st.error("Input tidak valid. Flowrate, diameter, density, dan viscosity harus lebih dari 0.")
        else:
            fittings_df, total_k = fitting_summary(fittings_input)
            v, re, f, dp = calculate_pipe_flow(flowrate, diameter, length, density, viscosity, roughness)
            minor_dp = minor_pressure_drop(total_k, density, v)
            elevation_dp = elevation_pressure_drop(density, elevation_delta)
            total_dp = dp + minor_dp + elevation_dp
            dp_per_100m = pressure_drop(f, 100, diameter, density, v)
            dp_display = convert_pressure_drop(dp, pressure_unit)
            minor_dp_display = convert_pressure_drop(minor_dp, pressure_unit)
            elevation_dp_display = convert_pressure_drop(elevation_dp, pressure_unit)
            total_dp_display = convert_pressure_drop(total_dp, pressure_unit)
            dp_per_100m_display = convert_pressure_drop(dp_per_100m, pressure_unit)
            relative_roughness = roughness / diameter
    
            st.subheader("📊 Hasil Perhitungan")
    
            col1, col2, col3 = st.columns(3)
            col1.metric("Velocity", f"{v:.2f} m/s")
            col2.metric("Reynolds", f"{re:.0f}")
            col3.metric("Total Pressure Drop", f"{total_dp_display:.2f} {pressure_unit}")
    
            col4, col5, col6 = st.columns(3)
            col4.metric("Major DP", f"{dp_display:.2f} {pressure_unit}")
            col5.metric("Minor DP", f"{minor_dp_display:.2f} {pressure_unit}")
            col6.metric("Elevation DP", f"{elevation_dp_display:.2f} {pressure_unit}")
    
            col7, col8 = st.columns(2)
            col7.metric("Major DP / 100 m", f"{dp_per_100m_display:.2f} {pressure_unit}")
            col8.metric("Elevation Delta", f"{elevation_delta:.2f} m")
    
            st.subheader("📈 Analisa")
    
            st.write(f"Flow Regime: **{flow_regime(re)}**")
            st.write(f"Relative Roughness (ε/D): {relative_roughness:.6f}")
            st.write(f"Friction Factor (f): {f:.5f}")
            st.write(f"Internal Diameter: {diameter:.4f} m")
            st.write(f"Total Minor Loss Coefficient (K): {total_k:.2f}")
            st.write(f"Elevation Pressure Component: {elevation_dp_display:.2f} {pressure_unit}")
    
            if fittings_df.empty:
                st.info("Tidak ada fitting dengan jumlah lebih dari 0.")
            else:
                st.write("Detail Minor Losses")
                st.dataframe(
                    fittings_df[["Fitting", "Qty", "K", "Total K"]],
                    use_container_width=True,
                    hide_index=True,
                )
    
            if v > 3:
                st.error("Velocity terlalu tinggi - risiko erosion.")
            elif v < 1:
                st.warning("Velocity terlalu rendah - risiko sedimentasi.")
            else:
                st.success("Velocity dalam range aman.")
    
            if relative_roughness < 0.0001:
                st.info("Pipe mendekati smooth.")
            elif relative_roughness < 0.01:
                st.info("Pipe dalam kondisi normal atau commercial steel.")
            else:
                st.warning("Pipe sangat kasar - pressure drop tinggi.")
    
            if total_dp_display > PRESSURE_UNITS[pressure_unit]["high_drop_limit"]:
                st.warning("Pressure drop tinggi - pertimbangkan ubah diameter.")
    
            st.subheader("📉 System Curve")
    
            upper_flowrate = max(int(flowrate) + 200, 250)
            flow_range = list(range(50, upper_flowrate + 1, 50))
            major_dp_list = []
            minor_dp_list = []
            total_dp_list = []
            dp_per_100m_list = []
    
            for q in flow_range:
                v_i, re_i, f_i, dp_i = calculate_pipe_flow(q, diameter, length, density, viscosity, roughness)
                minor_dp_i = minor_pressure_drop(total_k, density, v_i)
                total_dp_i = dp_i + minor_dp_i + elevation_dp
                dp_100_i = pressure_drop(f_i, 100, diameter, density, v_i)
                major_dp_list.append(convert_pressure_drop(dp_i, pressure_unit))
                minor_dp_list.append(convert_pressure_drop(minor_dp_i, pressure_unit))
                total_dp_list.append(convert_pressure_drop(total_dp_i, pressure_unit))
                dp_per_100m_list.append(convert_pressure_drop(dp_100_i, pressure_unit))
    
            total_pressure_column = f"Total Pressure Drop ({pressure_unit})"
            major_pressure_column = f"Major Pressure Drop ({pressure_unit})"
            minor_pressure_column = f"Minor Pressure Drop ({pressure_unit})"
            elevation_pressure_column = f"Elevation Pressure Drop ({pressure_unit})"
            pressure_100m_column = f"Major Pressure Drop / 100 m ({pressure_unit})"
            df = pd.DataFrame(
                {
                    "Flowrate (m3/h)": flow_range,
                    total_pressure_column: total_dp_list,
                    major_pressure_column: major_dp_list,
                    minor_pressure_column: minor_dp_list,
                    elevation_pressure_column: [elevation_dp_display] * len(flow_range),
                    pressure_100m_column: dp_per_100m_list,
                }
            )
    
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(df["Flowrate (m3/h)"], df[total_pressure_column], linewidth=2)
            ax.scatter(flowrate, total_dp_display, zorder=3)
            ax.annotate(
                "Operating Point",
                (flowrate, total_dp_display),
                xytext=(10, 10),
                textcoords="offset points",
            )
            ax.set_xlabel("Flowrate (m3/h)")
            ax.set_ylabel(total_pressure_column)
            ax.set_title("System Curve")
            ax.grid(True, alpha=0.25)
    
            st.pyplot(fig)
            st.dataframe(df, use_container_width=True, hide_index=True)
with npsh_tab:
    st.subheader("⚙️ Nett Positive Suction Head Calculator")
    st.caption("Hitung NPSH Available dan bandingkan dengan NPSH Required dari pump vendor.")

    npsh_pressure_unit = st.selectbox(
        "📏 Unit Pressure untuk NPSH",
        list(PRESSURE_UNITS),
        key="npsh_pressure_unit",
    )

    npsh_col1, npsh_col2 = st.columns(2)
    suction_pressure_value = npsh_col1.number_input(
        "🧭 Suction Pressure Absolute",
        min_value=0.0,
        value=101.325,
        step=1.0,
        key="suction_pressure_value",
        help="Gunakan tekanan absolut, bukan gauge. Default 101.325 kPa = atmosfer.",
    )
    vapor_pressure_value = npsh_col2.number_input(
        "🌡️ Vapor Pressure Absolute",
        min_value=0.0,
        value=3.17,
        step=0.1,
        key="vapor_pressure_value",
        help="Tekanan uap fluida pada temperatur operasi.",
    )

    npsh_col3, npsh_col4 = st.columns(2)
    suction_static_head = npsh_col3.number_input(
        "⛰️ Static Suction Head (meter)",
        value=0.0,
        step=0.5,
        key="suction_static_head",
        help="Positif jika liquid level berada di atas centerline pompa; negatif jika suction lift.",
    )
    suction_loss_value = npsh_col4.number_input(
        "🧩 Suction Line Loss",
        min_value=0.0,
        value=0.0,
        step=0.1,
        key="suction_loss_value",
        help="Total pressure loss di suction line dalam unit pressure yang dipilih.",
    )

    npsh_col5, npsh_col6 = st.columns(2)
    npsh_density = npsh_col5.number_input(
        "⚖️ Fluid Density NPSH (kg/m3)",
        min_value=0.0,
        value=1000.0,
        step=10.0,
        key="npsh_density",
    )
    npshr = npsh_col6.number_input(
        "📉 NPSH Required / NPSHr (meter)",
        min_value=0.0,
        value=3.0,
        step=0.1,
        key="npshr",
        help="Ambil dari pump curve/vendor data.",
    )

    if st.button("Hitung NPSH", type="primary", key="calculate_npsh"):
        if npsh_density <= 0:
            st.error("Density harus lebih dari 0.")
        else:
            pressure_factor = 1 / PRESSURE_UNITS[npsh_pressure_unit]["factor"]
            suction_pressure_pa = suction_pressure_value * pressure_factor
            vapor_pressure_pa = vapor_pressure_value * pressure_factor
            suction_loss_pa = suction_loss_value * pressure_factor

            pressure_head = suction_pressure_pa / (npsh_density * 9.80665)
            vapor_pressure_head = vapor_pressure_pa / (npsh_density * 9.80665)
            suction_loss_head = suction_loss_pa / (npsh_density * 9.80665)
            npsha = pressure_head + suction_static_head - vapor_pressure_head - suction_loss_head
            npsh_margin = npsha - npshr
            npsh_margin_percent = (npsh_margin / npshr * 100) if npshr > 0 else 0

            st.subheader("📊 Hasil NPSH")
            npsh_result_col1, npsh_result_col2, npsh_result_col3 = st.columns(3)
            npsh_result_col1.metric("NPSH Available", f"{npsha:.2f} m")
            npsh_result_col2.metric("NPSH Required", f"{npshr:.2f} m")
            npsh_result_col3.metric("NPSH Margin", f"{npsh_margin:.2f} m")

            if npsh_margin < 0:
                st.error("NPSHa lebih kecil dari NPSHr - risiko cavitation tinggi.")
            elif npsh_margin_percent < 10:
                st.warning("Margin NPSH rendah - pertimbangkan margin operasi lebih besar.")
            else:
                st.success("NPSH mencukupi untuk operasi berdasarkan input saat ini.")

            npsh_breakdown = pd.DataFrame(
                {
                    "Component": [
                        "Suction pressure head",
                        "Static suction head",
                        "Vapor pressure head",
                        "Suction line loss head",
                        "NPSH Available",
                    ],
                    "Head (m)": [
                        pressure_head,
                        suction_static_head,
                        -vapor_pressure_head,
                        -suction_loss_head,
                        npsha,
                    ],
                }
            )
            st.dataframe(npsh_breakdown, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(8, 4.5))
            bar_labels = ["NPSHa", "NPSHr", "Margin"]
            bar_values = [npsha, npshr, npsh_margin]
            colors = ["#2E86AB", "#F18F01", "#3BB273" if npsh_margin >= 0 else "#D64550"]
            ax.bar(bar_labels, bar_values, color=colors)
            ax.axhline(0, color="#444444", linewidth=0.8)
            ax.set_ylabel("Head (m)")
            ax.set_title("NPSH Comparison")
            ax.grid(True, axis="y", alpha=0.25)
            st.pyplot(fig)

