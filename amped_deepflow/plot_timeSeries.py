import csv
import matplotlib.pyplot as plt
import datetime
import os

DP_intra = 4
DP_inter = 1
TP_intra = 1
TP_inter = 1
PP_intra = 1
PP_inter = 1

DIR_TIME_SERIES = (
    f"DP_{DP_intra}_{DP_inter}_TP_{TP_intra}_{TP_inter}_PP_{PP_intra}_{PP_inter}"
)


def check_value_type(value):
    print(f"{value} - {type(value)}")
    if isinstance(value, str):
        return 0
    elif isinstance(value, float):
        return 1
    else:
        return 9


def read_csv_and_convert_to_tuples(file_path):
    data_tuples = []

    with open(file_path, "r") as csv_file:
        csv_reader = csv.reader(csv_file)

        # Skip the first row (header)
        next(csv_reader)
        next(csv_reader)
        rowCounter = 0

        for row in csv_reader:
            # Adjust the column indices based on your CSV file structure
            string_column1 = str(row[0]).strip("'")
            string_column2 = str(row[1]).strip("'").strip(" '")
            float_column1 = float(row[2])
            float_column2 = float(row[3])
            float_column3 = float(row[4])

            # Checking if the last column is a string or an integer
            if not "NONE" in row[5]:
                # print(row[5])
                column6 = float(row[5].strip(" "))
            else:
                column6 = 0

            column7 = str(row[7]).strip("'").strip(" '")
            column8 = str(row[7]).strip("'").strip(" '")
            column9 = str(row[8]).strip("'").strip(" '")

            if len(row) == 10:
                # print(row[9])
                column10 = float(row[9].strip(" "))
            else:
                column10 = 0

            tuple_data = (
                string_column1,
                string_column2,
                float_column1,
                float_column2,
                float_column3,
                column6,
                column7,
                column8,
                column9,
                column10,
            )
            data_tuples.append(tuple_data)

            # rowCounter += 1
            # if rowCounter >= 1000:
            #    break

    return data_tuples


def process_plot_time_domain(data):

    plot_BW_util = True

    time_points = []
    comm_series_status = []
    comp_series_status = []

    tp_comm_series_status = []
    dp_comm_series_status = []
    pp_comm_series_status = []

    dataVolume = []

    bw_util = []

    for (
        layer,
        dType,
        start_time,
        end_time,
        time_duration,
        dVolume,
        _,
        pType,
        _,
        pDegree,
    ) in data:

        time_points.extend(
            [
                datetime.datetime.fromtimestamp(start_time),
                datetime.datetime.fromtimestamp(end_time),
            ]
        )

        """time_points.extend(
            [
                start_time,
                end_time,
            ]
        )"""

        intra_node_BW = 1200000000000/8
        total_intra_node_BW = (
            19200000000000 / 8
        )  # This is multiple of number of GPUs per node times intra node BW

        if dType == "Comm":
            comm_series_status.extend([1, 1])
            comp_series_status.extend([0, 0])
            testBWUtil = (dVolume) / (time_duration)

            dataVolume.extend([(dVolume) / (1024 * 1024), (dVolume) / (1024 * 1024)])

            if pType == "DP":
                dp_comm_series_status.extend([1, 1])
                tp_comm_series_status.extend([0, 0])
                pp_comm_series_status.extend([0, 0])
                # Manually adding /2 because in training.py for DP it sends bits
                bw_util_percent = ((testBWUtil/8) / (intra_node_BW * DP_intra)) * 100
            elif pType == "TP":
                tp_comm_series_status.extend([1, 1])
                dp_comm_series_status.extend([0, 0])
                pp_comm_series_status.extend([0, 0])
                bw_util_percent = (
                    testBWUtil * 2 / (total_intra_node_BW * TP_intra)
                ) * 100
            elif pType == "PP":
                pp_comm_series_status.extend([1, 1])
                tp_comm_series_status.extend([0, 0])
                dp_comm_series_status.extend([0, 0])
                bw_util_percent = (testBWUtil / (intra_node_BW / 1)) * 100
            else:
                tp_comm_series_status.extend([0, 0])
                dp_comm_series_status.extend([0, 0])
                pp_comm_series_status.extend([0, 0])

            bw_util.extend([bw_util_percent, bw_util_percent])
        else:
            dataVolume.extend([0, 0])
            comm_series_status.extend([0, 0])
            comp_series_status.extend([1, 1])
            bw_util.extend([0, 0])

            tp_comm_series_status.extend([0, 0])
            dp_comm_series_status.extend([0, 0])
            pp_comm_series_status.extend([0, 0])

    plot_time_domain(
        3,
        dataX=[time_points],
        dataY=[
            comm_series_status,
            [dp_comm_series_status, tp_comm_series_status, pp_comm_series_status],
            dataVolume,
        ],
        xLabel=["Timestamp (ns)"],
        yLabel=["on/off", "on/off", "MB"],
        pltTitles=[
            "Communication steps",
            "Individual Parallelism",
            "Data Volume",
        ],
        showLabels=[False, False, True],
        seriesName=[
            "Overall communication",
            ["Data parallel", "Tensor parallel", "Pipeline Parallel"],
            "Data Volume",
        ],
    )

    # plt.figure(figsize=(10, 6))

    """if plot_BW_util:
        plts = 3
    else:
        plts = 2

    fig, axs = plt.subplots(plts, 1, figsize=(10, 6), sharex=True)

    # First subplot (single series)
    x = time_points

    axs[0].step(
        x, comm_series_status, where="post", label="Overall communication", color="blue"
    )
    axs[0].set_title("Communication duty cycles")
    axs[0].set_xlabel("Time")
    axs[0].set_ylabel("Communication step")
    axs[0].legend()
    axs[0].autoscale(enable=True, axis="x", tight=True)

    # Second subplot (three series)
    axs[1].step(
        x, dp_comm_series_status, where="post", label="Data parallel", color="blue"
    )
    axs[1].step(
        x, tp_comm_series_status, where="post", label="Tensor parallel", color="green"
    )
    axs[1].step(
        x, pp_comm_series_status, where="post", label="Pipeline Parallel", color="red"
    )
    axs[1].set_title("Paralleism specific communications")
    axs[1].set_xlabel("Time")
    axs[1].set_ylabel("Communication step")
    axs[1].legend()
    axs[1].autoscale(enable=True, axis="x", tight=True)

    if plot_BW_util:
        axs[2].step(
            x, bw_util, where="post", label="Achieved Bandwidth percent", color="blue"
        )
        axs[2].set_title("BW utilization")
        axs[2].set_xlabel("Time")
        axs[2].set_ylabel("BW (%)")
        axs[2].legend()
        axs[2].autoscale(enable=True, axis="x", tight=True)

    plt.tight_layout()
    plt.show()"""


def plot_time_domain(
    numPlots=1, dataX=[], dataY=[], xLabel=[], yLabel=[], pltTitles=[], showLabels=[], seriesName = []
):

    if numPlots == 1:
        plt_dataY = dataY
    else:
        plt_dataY = []
        for i in range(numPlots):
            plt_dataY.append(dataY[i])

    # First subplot (single series)
    x = dataX[0]

    fig, axs = plt.subplots(numPlots, 1, figsize=(10, 6), sharex=True)

    for i in range(numPlots):

        if isinstance(plt_dataY[i][0], int):
            print("Single series")
            axs[i].step(
                x,
                plt_dataY[i],
                where="post",
                label=seriesName[i],
                color="blue",
            )
        else:
            print("Multi plots")
            for multiPlots in range(len(plt_dataY[i])):
                axs[i].step(
                    x,
                    plt_dataY[i][multiPlots],
                    where="post",
                    label=seriesName[i][multiPlots]
                )

        if showLabels[i] == True:
            for xy in zip(x, plt_dataY[i]):  # <--
                # axs[i].annotate("(%s, %s)" % xy, xy=xy, textcoords="data")  # <--
                if xy[1] > 0:
                    axs[i].annotate("(%s)" % xy[1], xy=xy, textcoords="data")  # <--
        axs[i].set_title(pltTitles[i])
        axs[i].set_xlabel(xLabel[0])
        axs[i].set_ylabel(yLabel[i])
        axs[i].legend()
        axs[i].autoscale(enable=True, axis="x", tight=True)

    plt.tight_layout()
    plt.show()


def list_files(directory_path):
    file_list = [
        f
        for f in os.listdir(directory_path)
        if os.path.isfile(os.path.join(directory_path, f))
    ]
    return file_list


# Example usage:
current_directory = os.getcwd()
script_directory = os.path.dirname(os.path.abspath(__file__))

outputDir = script_directory + os.sep + "output_files" + os.sep + "amped_deepflow" + os.sep + DIR_TIME_SERIES

filesInDir = list_files(outputDir)

timeSeriesFile = ''
timeSeriesFile_singleGPU = ''

for cFile in filesInDir:
    if "_time_series.csv" in cFile:
        timeSeriesFile = outputDir + os.sep + cFile
    elif "_time_series_single_GPU.csv" in cFile:
        timeSeriesFile_singleGPU = outputDir + os.sep + cFile

print(timeSeriesFile)
print(timeSeriesFile_singleGPU)

"""csv_file_path = (
    script_directory
    + os.sep
    + "output_files"
    + os.sep
    + "NEW_DP_4_1_TP_1_1_PP_1_1"
    + os.sep
    + "2024-02-11_15-02-35_time_series.csv"
)  # Replace with the actual path to your CSV file"""

data = read_csv_and_convert_to_tuples(timeSeriesFile)

process_plot_time_domain(data)
